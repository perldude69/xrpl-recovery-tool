CC = g++
HIPCC = hipcc
CFLAGS = -O3 -Wall
LDFLAGS = -lssl -lcrypto -lpthread -lsecp256k1

TARGET = recovery
GPU_TARGET = recovery_gpu
GPU_FULL_TARGET = recovery_gpu_full
SRC = recovery.cpp
GPU_SRC = recovery_gpu.hip
GPU_FULL_SRC = recovery_gpu_full.hip

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

gpu: $(GPU_SRC)
	$(HIPCC) -O3 $(GPU_SRC) -o $(GPU_TARGET) $(LDFLAGS)

gpu_full: $(GPU_FULL_SRC)
	$(HIPCC) -O3 $(GPU_FULL_SRC) -o $(GPU_FULL_TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET) $(GPU_TARGET) $(GPU_FULL_TARGET)
