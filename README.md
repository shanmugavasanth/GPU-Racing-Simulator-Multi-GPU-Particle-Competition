# Competing GPUs – Multi-GPU Particle Racing Simulation

A CUDA-based simulation where multiple GPUs compete in parallel to move particle teams across a 2D grid. Built as part of the [CUDA at Scale for the Enterprise](https://www.coursera.org/learn/cuda-at-scale-for-the-enterprise) course on Coursera.

---

## 📌 Project Overview

This project implements a competitive particle racing simulation using multiple CUDA GPUs. Each GPU independently manages a team of particles racing across a 2D grid, computing physics updates (position, velocity, and collision detection) in parallel. The GPU that finishes moving all its particles to the target zone first is declared the winner.

The simulation demonstrates:
- Multi-GPU workload distribution using `cudaSetDevice()`
- Independent CUDA kernel execution per GPU
- Frame-level synchronization using CUDA Events
- Real-time performance comparison across GPUs

---

## 🏗️ Architecture

```
main.cpp
├── Initialize N GPUs using cudaGetDeviceCount()
├── Assign particle teams to each GPU via cudaSetDevice()
├── Launch physics kernels in parallel (position, velocity, collision)
├── Synchronize frames using cudaEventRecord() / cudaEventSynchronize()
└── Declare winner based on first GPU to move all particles to target zone
```

---

## 🚀 Requirements

- CUDA Toolkit 11.0+
- NVIDIA GPU(s) with Compute Capability 6.0+
- GCC / G++ compiler
- Linux or Windows with CUDA-compatible drivers

---

## 🔧 Build & Run

```bash
# Clone the repository
git clone https://github.com/shanmugavasanth/GPU-Racing-Simulator-Multi-GPU-Particle-Competition.git
cd competing-gpus

# Compile
nvcc -o competing_gpus main.cu -lcuda

# Run
./competing_gpus
```

---

## 📐 Key CUDA Concepts Used

| Concept | Usage |
|---|---|
| `cudaSetDevice(id)` | Assigns kernel execution to a specific GPU |
| `cudaGetDeviceCount()` | Detects number of available GPUs |
| `cudaEventRecord()` | Marks timing points for synchronization |
| `cudaEventSynchronize()` | Waits for GPU events to complete |
| Parallel Kernels | Physics updates run independently per GPU |

---

## 📊 Results

Each GPU processes its particle team independently. At the end of each frame, results are synchronized and compared. The simulation prints which GPU completed the race first and the time taken per GPU, highlighting how inter-GPU communication overhead affects real-time performance.

---

## 📁 Project Structure

```
competing-gpus/
├── main.cu          # Main simulation logic
├── kernel.cu        # CUDA physics kernels
├── utils.h          # Helper functions
├── README.md        # This file
```

---

## 📚 Course

This project was developed as an Honors Peer-graded Assignment for:

> **CUDA at Scale for the Enterprise** – Module 2: Multiple CPU/GPU Systems  
> Coursera | NVIDIA Deep Learning Institute

---

## 📝 License

MIT License – feel free to use and modify.
