# For more information about using CMake with Android Studio, read the
# documentation: https://d.android.com/studio/projects/add-native-code.html

# Sets the minimum version of CMake required to build the native library.

cmake_minimum_required(VERSION 3.10.2)

# Declares and names the project.

project("rk3576_npu")


include_directories(${CMAKE_SOURCE_DIR}/include)
LINK_DIRECTORIES(${CMAKE_SOURCE_DIR}/${ANDROID_ABI})


#要去找到这个库的
add_library(libopencv_java4
        SHARED
        IMPORTED)
set_target_properties(
        libopencv_java4
        PROPERTIES IMPORTED_LOCATION
        ${CMAKE_SOURCE_DIR}/${ANDROID_ABI}/libopencv_java4.so)

add_library(librknnrt
        SHARED
        IMPORTED)
set_target_properties(
        librknnrt
        PROPERTIES IMPORTED_LOCATION
        ${CMAKE_SOURCE_DIR}/${ANDROID_ABI}/librknnrt.so)

add_library(librga
        SHARED
        IMPORTED)
set_target_properties(
        librga
        PROPERTIES IMPORTED_LOCATION
        ${CMAKE_SOURCE_DIR}/${ANDROID_ABI}/librga.so)

add_library(libusb-1.0
        SHARED
        IMPORTED)
set_target_properties(
        libusb-1.0
        PROPERTIES IMPORTED_LOCATION
        ${CMAKE_SOURCE_DIR}/${ANDROID_ABI}/libusb-1.0.so)

add_library( # Sets the name of the library.
             native-lib

             # Sets the library as a shared library.
             SHARED

             # Provides a relative path to your source file(s).
             native-lib.cpp
             CameraProducer.cpp
             FrameDecoder.cpp
             NpuConsumer.cpp
             YoloDetector.cpp
             post_process.cc
            EsrganDetector.cpp
            SrConsumer.cpp
            VideoRecorder.cpp)



# Searches for a specified prebuilt library and stores the path as a
# variable. Because CMake includes system libraries in the search path by
# default, you only need to specify the name of the public NDK library
# you want to add. CMake verifies that the library exists before
# completing its build.

find_library( # Sets the name of the path variable.
              log-lib

              # Specifies the name of the NDK library that
              # you want CMake to locate.
              log )

# Specifies libraries CMake should link to your target library. You
# can link multiple libraries, such as libraries you define in this
# build script, prebuilt third-party libraries, or system libraries.

target_link_libraries( # Specifies the target library.
                       native-lib android opencv_java4 log avcodec-60 avdevice-60 avfilter-9 avformat-60 avutil-58 postproc-57 swresample-4 swscale-7 rknnrt rga usb-1.0

                       # Links the target library to the log library
                       # included in the NDK.
                       ${log-lib} )