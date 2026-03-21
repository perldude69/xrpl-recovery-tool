HIPCC = hipcc
CFLAGS = -O3 -fPIC -D__HIP_PLATFORM_AMD__
LDFLAGS = 

# Source files
GPU_SRC = recovery_gpu.hip
WRAPPER_SRC = gpu_hip.cpp

# Output
LIB = libgpu_hip.a

all: $(LIB)

$(LIB): $(GPU_SRC) $(WRAPPER_SRC)
	$(HIPCC) $(CFLAGS) -c $(GPU_SRC) -o recovery_gpu.o
	$(HIPCC) $(CFLAGS) -c $(WRAPPER_SRC) -o gpu_hip.o
	ar rcs $(LIB) recovery_gpu.o gpu_hip.o

clean:
	rm -f *.o $(LIB)

.PHONY: all clean