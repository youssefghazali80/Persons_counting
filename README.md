# Exercise 06 — Background Subtraction & People Counting

**Course:** MA-INF 2201 / MA-MOROB-M04 Computer Vision  
**University:** University of Bonn  
**Semester:** WS 25/26  
---

## Overview

This repository contains the solution for **Exercise 06** of the Computer Vision course.  
The assignment consists of two tasks:

1. **Background Subtraction (Task 1)** using a Mixture of Gaussians (MOG).
2. **Counting the Number of People (Task 2)** in a short video clip of 15 consecutive frames.

The background subtraction method is based on:

> C. Stauffer and W. E. L. Grimson,  
> *Adaptive Background Mixture Models for Real-Time Tracking*, CVPR 1999.

---

## Repository Structure

├── imgs/ # Input image frames (e.g., 0001.jpg – 0015.jpg)
├── task1.py # Background subtraction (MOG)
├── task2.py # People counting using foreground masks
├── report.pdf # Report describing the counting methodology
├── README.md # This file

---

## Task 1 — Background Subtraction

In Task 1, a per-pixel **Mixture of Gaussians (MOG)** background model is implemented in RGB color space.

### Settings (as required by the assignment)
- Number of Gaussians: **3**
- Learning rate: **0.01**
- Background threshold: **0.5**
- Covariance: isotropic (same variance for all color channels)

Each pixel is classified as:
- **Background (0 / black)**
- **Foreground (255 / white)**

The first three frames (`0001.jpg`, `0002.jpg`, `0003.jpg`) are processed and displayed as foreground–background masks.

---

## Task 2 — Counting the Number of People

Task 2 uses the foreground masks from Task 1 to count the number of **unique people** appearing in a 15-frame video clip. A person appearing in multiple frames is counted only once.

### Method Overview

1. Apply background subtraction to each frame.
2. Remove noise from the foreground mask using a **median filter**.
3. Extract connected components using `cv2.findContours`.
4. Convert components to bounding boxes.
5. Filter detections using:
   - minimum area
   - aspect ratio (people are typically taller than wide)
6. Associate detections across frames using centroid-based matching.

The final output of `task2.py` is the total number of unique people detected in the video.

---


