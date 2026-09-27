#pragma once

#include <cstddef>      // size_t
#include <string>       // std::string
#include <sys/types.h>  // off_t

class MmapArena{
    private: 
        int fd_=-1;
        void* data_ = nullptr;
        size_t capacity_ = 0;
        bool read_only_=false;
   
    public:
        explicit MmapArena(const std::string& path, size_t initial_cap,  bool );



        MmapArena(const MmapArena& ) = delete; 
        MmapArena&  operator=(const MmapArena&) = delete;

        MmapArena(MmapArena&& other) noexcept;
        MmapArena& operator=(MmapArena&& other) noexcept;

        char* data() ;
        const char* data() const;
        void resize(size_t new_capacity);
        size_t capacity() const;

        void sync();

        ~MmapArena();
};