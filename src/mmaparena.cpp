#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <stdexcept>
#include <string>
#include <cerrno>
#include <cstring>
#include "../include/mmaparena.hpp"

MmapArena::MmapArena(const std::string& path, size_t initial_cap,  bool read_only) 
    : capacity_(initial_cap), read_only_(read_only){

        int open_flags = read_only_ ? O_RDONLY : (O_RDWR | O_CREAT);
        int prot_flags = read_only_ ? PROT_READ : (PROT_READ | PROT_WRITE);



    fd_ = open(path.c_str(), open_flags, 0644);
    if (fd_ == -1) {
        throw std::runtime_error("Failed to open file: " + std::string(strerror(errno)));
    }

   
    struct stat st;
    if (fstat(fd_, &st) == -1) {
        close(fd_);
        throw std::runtime_error("Failed to fstat file: " + std::string(strerror(errno)));
    }

    
    if (read_only_) {
        if (st.st_size == 0) {
            close(fd_);
            throw std::runtime_error("Cannot mmap an empty file in read-only mode");
        }
        // In read-only mode, the capacity is strictly the file's current size
        capacity_ = static_cast<size_t>(st.st_size);
    } else {
        // Read/Write mode : we make size_ atleast capacity_
        if (st.st_size < static_cast<off_t>(capacity_)) {
            if (ftruncate(fd_, capacity_) == -1) {
                close(fd_);
                throw std::runtime_error("Failed to set file size:" + std::string(strerror(errno)));
            }
        } else {
            //so that bigger and already present files dont loose data
            capacity_ = static_cast<size_t>(st.st_size);
        }
    }

   
    data_ = mmap(nullptr, capacity_, prot_flags, MAP_SHARED, fd_, 0);
    if (data_ == MAP_FAILED) {
        close(fd_);
        throw std::runtime_error("mmap failed: " + std::string(strerror(errno)));
    }

}

// --- Move Constructor ---
MmapArena::MmapArena(MmapArena&& other) noexcept
    : fd_(other.fd_),data_(other.data_),capacity_(other.capacity_),read_only_(other.read_only_) 
{
    // Neutralize the source object so its destructor does not release the resources
    other.fd_ = -1;
    other.data_ = nullptr;
    other.capacity_ = 0;
}


MmapArena& MmapArena::operator=(MmapArena&& other) noexcept {
    //  
    if (this != &other) {
        //  release mapping if held currently
        if (data_ != nullptr && data_ != MAP_FAILED) {
            munmap(data_, capacity_);
        }
        if (fd_ != -1) {
            ::close(fd_);
        }

        
        fd_ = other.fd_;
        data_ = other.data_;
        capacity_ = other.capacity_;
        read_only_ = other.read_only_;

       //neutralize other so that its destructor doesnt affect the moved file.
        other.fd_ = -1;
        other.data_ = nullptr;
        other.capacity_ = 0;
    }
    return *this;
}

char* MmapArena::data(){
    return static_cast<char*>(data_);
}

const char* MmapArena::data() const{
    return static_cast<const char*>(data_);
}

void MmapArena::resize(size_t new_capacity){
    if(new_capacity<=capacity_){
        return;
    }
    if(read_only_){
        throw std::runtime_error("cant resize read only storage");
    }
    sync();
    if (ftruncate(fd_,new_capacity)==-1){
        throw std::runtime_error ("ftruncate failed during resize: " + std::string(strerror(errno)));
    }
    munmap(data_,capacity_);
    data_= mmap(nullptr,new_capacity,PROT_READ | PROT_WRITE, MAP_SHARED, fd_,0);
    if (data_ == MAP_FAILED) {
        close(fd_);
        throw std::runtime_error("mmap failed during resize: " + std::string(strerror(errno)));
    }

    capacity_=new_capacity;

}

void MmapArena::sync() {
    if(msync(data_,capacity_,MS_SYNC)){
        throw std::runtime_error("Failed to sync changes to mapped file:" + std::string(strerror(errno)));
    }
}

size_t MmapArena::capacity() const{
    return capacity_;
}

MmapArena::~MmapArena() {

    if(data_!=nullptr && data_!= MAP_FAILED){
            munmap(data_,capacity_);
            data_=nullptr;
    }

  if(fd_ != -1){
    close(fd_);
    fd_=-1;
  }
}
