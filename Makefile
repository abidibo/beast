CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra -std=gnu11
LDFLAGS  = -fopenmp -lm -lcurl

SRC = src/gguf.c src/kernels.c src/tokenizer.c src/model.c src/json.c \
      src/tools.c src/chat.c src/server.c src/main.c
OBJ = $(SRC:.c=.o)

# Optional CUDA backend: `make CUDA=1` (needs nvcc; -arch=native requires
# the GPU to be present at build time)
CUDA      ?= 0
NVCC      ?= nvcc
NVCCFLAGS ?= -O3 -arch=native -std=c++17
CUDA_HOME ?= /usr/local/cuda
ifeq ($(CUDA),1)
CFLAGS  += -DBEAST_CUDA
OBJ     += src/cuda.o
LDFLAGS += -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib -lcudart -lstdc++
endif

beast: $(OBJ)
	$(CC) -o $@ $(OBJ) $(LDFLAGS)

%.o: %.c src/beast.h src/quants.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/cuda.o: src/cuda.cu src/beast.h src/quants.h
	$(NVCC) $(NVCCFLAGS) -DBEAST_CUDA -c -o $@ $<

test: tests/test_kernels.c src/beast.h src/kernels.c
	$(CC) $(CFLAGS) -Isrc -o run_tests tests/test_kernels.c src/gguf.c -fopenmp -lm
	./run_tests

HELLO_MODEL ?= models/qwen2.5-0.5b-instruct-q4_k_m.gguf

hello: beast
	./beast $(HELLO_MODEL) -t 0 -n 32 -p "$$(printf '<|im_start|>user\nSay exactly: Hello, world!<|im_end|>\n<|im_start|>assistant\n')"

clean:
	rm -f $(SRC:.c=.o) src/cuda.o beast run_tests

.PHONY: test hello clean
