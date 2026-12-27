\# PDC-101 | Parallel and Distributed Computing



A collection of \*\*101 practice programs\*\* developed throughout the Parallel and Distributed Computing (PDC) course. This repository documents hands-on learning and experimentation with parallel programming, distributed computing, and performance-oriented algorithms using \*\*MPICH (MPI)\*\* and \*\*OpenMP\*\* in C.



The objective is to explore different approaches to parallelization, understand communication and synchronization between processes and threads, and implement solutions to computational problems using parallel programming models.



\## Repository Structure



The repository consists of an Excel workbook and a collection of program implementations.



\### 1. Course Log



\*\*File:\*\* `Parallel and Distributed Computing Course log.xlsx`



The Excel workbook contains two worksheets:



\- \*\*Course Log:\*\* Tracks course lectures, covered concepts, and practical progress throughout the course.

\- \*\*Program Repository:\*\* Provides an organized record of the 101 programs, including their descriptions and related information.



\### 2. Program Files



The repository contains the actual C source files, organized by lecture and topic.



\- Programs before Lecture 24 use \*\*MPICH (MPI)\*\*.

\- Programs from Lecture 24 onward use \*\*OpenMP\*\*.



\## Technologies \& Programming Models



\- \*\*C\*\* – Primary programming language.

\- \*\*MPICH / MPI\*\* – Message Passing Interface for distributed-memory parallel programming.

\- \*\*OpenMP\*\* – Shared-memory parallel programming using multithreading.

\- \*\*Ubuntu / Linux\*\* – Development and execution environment.



\## Topics Covered



\### 1. MPICH / MPI – Distributed Computing



Programs exploring distributed-memory computing and communication between multiple processes.



Topics include:



\- MPI initialization, process ranks, and communicator size.

\- Point-to-point communication (`MPI\_Send`, `MPI\_Recv`).

\- Collective communication (`MPI\_Bcast`, `MPI\_Scatter`, `MPI\_Gather`).

\- Reduction operations (`MPI\_Reduce`, `MPI\_Allreduce`).

\- Parallel searching and sorting algorithms.

\- Matrix operations and array processing.

\- Parallel image processing.

\- Process synchronization and workload distribution.

\- Performance measurement and execution-time comparison.



\### 2. OpenMP – Shared-Memory Computing



OpenMP implementations begin from \*\*Lecture 24 onward\*\*.



Topics include:



\- Parallel regions and thread management.

\- Parallel loops (`parallel for`).

\- Shared and private variables.

\- Critical sections and synchronization.

\- Atomic operations.

\- Reduction clauses.

\- Loop scheduling.

\- Race conditions and concurrent access.

\- Parallel searching and summation.

\- Monte Carlo simulation for estimating π.

\- Sequential and parallel performance comparison.



\## Compilation \& Execution



\### MPICH / MPI



Compile using `mpicc`:



```bash

mpicc program.c -o program

```



Execute using `mpiexec`:



```bash

mpiexec -n 4 ./program

```



\### OpenMP



Compile with OpenMP support enabled:



```bash

gcc -fopenmp program.c -o program

```



Execute:



```bash

./program

```



\## AI Assistance \& Academic Transparency



AI tools were used as development assistants while preparing the practice programs in this repository. Their assistance included code generation, exploring implementation approaches, debugging, and understanding programming concepts.



\*\*Exception:\*\* Programs completed as part of course quizzes were written independently in the examination setting, without AI assistance.



This repository is maintained as a learning and practice resource, documenting the practical implementation of concepts covered throughout the course.



\## Purpose



This repository serves as:



\- A record of practical work completed during the PDC course.

\- A reference for MPI and OpenMP programming in C.

\- A collection of implementations for practicing parallel algorithms and communication patterns.

\- A learning resource for understanding shared-memory and distributed-memory computing.



\---



\*\*Course:\*\* Parallel and Distributed Computing (PDC)  

\*\*Total Programs:\*\* 101  

\*\*Programming Language:\*\* C  

\*\*Programming Models:\*\* MPICH (MPI) \& OpenMP

