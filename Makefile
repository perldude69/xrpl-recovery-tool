CC = g++
HIPCC = hipcc
CFLAGS = -O3 -Wall
HIPCFLAGS = -O3 --offload-arch=gfx1103 -D__HIP_PLATFORM_AMD__
LDFLAGS = -lssl -lcrypto -lpthread -lsecp256k1
HIPLDFLAGS = -lssl -lcrypto -lpthread -lsecp256k1

TARGET = recovery
CPU_SRC = recovery.cpp
GPU_SRC = recovery_gpu.hip
WORDLIST_SRC = wordlist.c
CPU_OBJ = recovery.o
GPU_OBJ = recovery_gpu.o
WORDLIST_OBJ = wordlist.o

all: $(TARGET)

$(TARGET): $(CPU_OBJ) $(GPU_OBJ) $(WORDLIST_OBJ)
	$(HIPCC) $(CPU_OBJ) $(GPU_OBJ) $(WORDLIST_OBJ) -o $(TARGET) $(HIPLDFLAGS)

$(CPU_OBJ): $(CPU_SRC)
	$(CC) $(CFLAGS) -c $(CPU_SRC) -o $(CPU_OBJ)

$(GPU_OBJ): $(GPU_SRC)
	$(HIPCC) $(HIPCFLAGS) -c $(GPU_SRC) -o $(GPU_OBJ)

$(WORDLIST_OBJ): $(WORDLIST_SRC)
	$(CC) $(CFLAGS) -c $(WORDLIST_SRC) -o $(WORDLIST_OBJ)

clean:
	rm -f $(TARGET) $(CPU_OBJ) $(GPU_OBJ) $(WORDLIST_OBJ)
