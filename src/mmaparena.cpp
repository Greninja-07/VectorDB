#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <stdexcept>
#include <string>
#include <cerrno>
#include <cstring>
#include <cassert>
#include <cstdint>
#include "../include/mmaparena.hpp"



MmapArena::MmapArena(const std::string& path, size_t initial_cap, bool read_only)
    : capacity_(initial_cap), read_only_(read_only) {

    // O_CLOEXEC: don't leak this fd into child processes spawned later
    // (e.g. a benchmark harness forking subprocesses).
    int open_flags = read_only_ ? (O_RDONLY | O_CLOEXEC)
                                 : (O_RDWR | O_CREAT | O_CLOEXEC);
    int prot_flags = read_only_ ? PROT_READ : (PROT_READ | PROT_WRITE);

    if (!read_only_ && initial_cap == 0) {
        throw std::runtime_error("initial capacity must be > 0 in read-write mode");
    }

    fd_ = open(path.c_str(), open_flags, 0644);
    if (fd_ == -1) {
        throw std::runtime_error("Failed to open file: " + std::string(strerror(errno)));
    }

    struct stat st;
    if (fstat(fd_, &st) == -1) {
        close(fd_);
        fd_ = -1;
        throw std::runtime_error("Failed to fstat file: " + std::string(strerror(errno)));
    }

    if (read_only_) {
        if (st.st_size == 0) {
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("Cannot mmap an empty file in read-only mode");
        }
        // In read-only mode, the capacity is strictly the file's current size.
        capacity_ = static_cast<size_t>(st.st_size);
    } else {
        // Read/write mode: ensure the file is at least capacity_ bytes.
        if (st.st_size < static_cast<off_t>(capacity_)) {
            if (ftruncate(fd_, static_cast<off_t>(capacity_)) == -1) {
                close(fd_);
                fd_ = -1;
                throw std::runtime_error("Failed to set file size: " + std::string(strerror(errno)));
            }
        } else {
            // Bigger, already-populated files keep their existing size
            // rather than being truncated down and losing data.
            capacity_ = static_cast<size_t>(st.st_size);
        }
    }

    data_ = mmap(nullptr, capacity_, prot_flags, MAP_SHARED, fd_, 0);
    if (data_ == MAP_FAILED) {
        close(fd_);
        fd_ = -1;
        data_ = nullptr;
        throw std::runtime_error("mmap failed: " + std::string(strerror(errno)));
    }

    assert(reinterpret_cast<uintptr_t>(data_) % kAlignment == 0 &&
           "mmap() base address is not kAlignment-aligned");
}

// --- Move Constructor ---
MmapArena::MmapArena(MmapArena&& other) noexcept
    : fd_(other.fd_), data_(other.data_), capacity_(other.capacity_), read_only_(other.read_only_) {
    // Neutralize the source object so its destructor does not release the
    // resources this object now owns.
    other.fd_ = -1;
    other.data_ = nullptr;
    other.capacity_ = 0;
}

MmapArena& MmapArena::operator=(MmapArena&& other) noexcept {
    if (this != &other) {
        release();  // tear down whatever this object currently holds, if anything

        fd_ = other.fd_;
        data_ = other.data_;
        capacity_ = other.capacity_;
        read_only_ = other.read_only_;

        other.fd_ = -1;
        other.data_ = nullptr;
        other.capacity_ = 0;
    }
    return *this;
}

char* MmapArena::data() {
    return static_cast<char*>(data_);
}

const char* MmapArena::data() const {
    return static_cast<const char*>(data_);
}

void MmapArena::resize(size_t new_capacity) {
    if (new_capacity <= capacity_) {
        return;
    }
    if (read_only_) {
        throw std::runtime_error("cant resize read only storage");
    }

    sync();

    if (ftruncate(fd_, static_cast<off_t>(new_capacity)) == -1) {
        throw std::runtime_error("ftruncate failed during resize: " + std::string(strerror(errno)));
    }

    // Map the NEW region before touching the old one. If this fails, the
    // file has already been grown on disk (harmless — ftruncate growing a
    // file is idempotent / not something we need to undo) but this object's
    // old mapping (data_/capacity_) is still fully intact and usable, so the
    // object remains valid after the throw below. This is the fix for the
    // previous version, which unmapped the old region first and could leave
    // the object with data_ == MAP_FAILED and a double-closed fd if the new
    // mmap() call failed.
    void* new_data = mmap(nullptr, new_capacity, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (new_data == MAP_FAILED) {
        throw std::runtime_error("mmap failed during resize: " + std::string(strerror(errno)));
    }

    // New mapping succeeded — now it's safe to release the old one.
    munmap(data_, capacity_);

    data_ = new_data;
    capacity_ = new_capacity;

    assert(reinterpret_cast<uintptr_t>(data_) % kAlignment == 0 &&
           "mmap() base address is not kAlignment-aligned after resize");
}

void MmapArena::sync() {
    if (msync(data_, capacity_, MS_SYNC)) {
        throw std::runtime_error("Failed to sync changes to mapped file: " + std::string(strerror(errno)));
    }
}

size_t MmapArena::capacity() const {
    return capacity_;
}

void MmapArena::release() noexcept {
    if (data_ != nullptr && data_ != MAP_FAILED) {
        munmap(data_, capacity_);
        data_ = nullptr;
    }
    if (fd_ != -1) {
        close(fd_);
        fd_ = -1;
    }
}

MmapArena::~MmapArena() {
    release();
}
