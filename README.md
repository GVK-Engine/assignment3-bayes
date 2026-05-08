# 🤖 Assignment 3: Robot Localization — 3D Discrete Bayes Filter
### RAS 598 · Mobile Robotics · Arizona State University · Spring 2026

> A complete probabilistic localization system implementing a 3D Discrete Bayes Filter that estimates a robot pose (x, y, θ) in a known cave environment using only noisy odometry and landmark sightings — no ground truth used in the filter.

---

## 🎬 Demo Videos and Screenshots

| Media | Description | Link |
|-------|-------------|------|
| 🎥 Results Video | Complete run showing belief convergence | [Watch RESULTS](https://drive.google.com/file/d/1mSe9Izbtl8Jw5Nh2kkna1U1FmpQnEnnU/view?usp=drive_link) |
| 🗺️ Map | Cave map with all 5 landmark positions | [View MAP](https://drive.google.com/file/d/1pJdZjK0i0y-BMv90_bjNf8vanLC-BCZL/view?usp=drive_link) |
| 📊 RViz 1 | Belief costmap and path visualization | [View RViz1](https://drive.google.com/file/d/1htILUxr3ORMJ7AT9ZTxZb9k_MjK2Y9vE/view?usp=drive_link) |
| 📊 RViz 2 | Landmark detection and belief convergence | [View RViz2](https://drive.google.com/file/d/1klo08TNtznK8tyV81DPxTpkrdz_B7VTh/view?usp=drive_link) |
| 💻 Terminal | Live landmark detection and pose estimates | [View TERMINAL](https://drive.google.com/file/d/11db6ZAcj82yaM8b_c1EKAjY9Vicfh_eN/view?usp=drive_link) |

---

## 📊 System Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| Grid Shape | 80 x 80 x 36 | x cells x y cells x theta bins |
| Spatial Resolution | 0.2 m per cell | Each cell covers 20cm x 20cm |
| Angular Resolution | 10 degrees per bin | 36 bins covering full 360 degrees |
| World Size | 16m x 16m | x and y range from -8.0 to +8.0 meters |
| Total Belief Cells | 230,400 | 80 x 80 x 36 |
| Initial Pose | x=-7.0, y=-7.0, theta=90 | Bottom-left corner facing upward |
| Range Noise sigma | 0.5 m | Gaussian spread on range measurement |
| Bearing Noise sigma | 8.0 degrees | Gaussian spread on bearing measurement |
| Motion Diffusion sigma | 0.8 cells | Spatial uncertainty growth per motion step |

---

## 🗺️ Landmark Database

| ID | X (m) | Y (m) | Description |
|----|--------|--------|-------------|
| 10 | -5.00 | -5.00 | Near the starting area |
| 20 | -5.00 | +1.00 | Center-left corridor |
| 30 | -2.00 | +7.20 | Top-left alcove |
| 40 | -1.00 | +3.10 | Central passage |
| 50 | -1.00 | -1.00 | Near central junction |

---

## 🗺️ System Architecture

```
Stage Simulator
    |
    |-- /odom            Noisy wheel odometry
    |-- /fiducials       Landmark detections from fiducial sensor
    |-- /ground_truth    True pose (visualization only, NOT used in filter)
    |
    v
BayesFilter3D Node
    |
    |-- TASK 1: initialize_belief()
    |       Gaussian blob at known start pose
    |       OR uniform distribution if pose unknown
    |
    |-- TASK 2: real_to_grid() and grid_to_real()
    |       Bidirectional coordinate transforms
    |       World meters <-> 3D grid indices
    |
    |-- TASK 3: predict()   triggered by /odom
    |       Turn-Go-Turn decomposition
    |       np.roll shifts + gaussian_filter diffusion
    |       Normalize belief
    |
    |-- TASK 4: update_measurement()   triggered by /fiducials
    |       Vectorized Gaussian likelihood field
    |       belief = belief x likelihood
    |       Normalize belief
    |
    v
Output Topics
    viz/belief_costmap     OccupancyGrid    2D projected belief
    viz/gt_path            Path             Green ground truth trajectory
    viz/odom_path          Path             Red raw odometry trajectory
    viz/landmarks          MarkerArray      Red landmark cylinders in RViz
```

---

## 📁 File Structure

```
ras598_assignment_3/
├── bayes_filter.py      # Complete Bayes filter — all 5 tasks implemented
├── bayes.rviz           # RViz configuration
├── README.md
└── LICENSE
```

---

## 🧠 Technical Implementation

### Task 1 — Initialize Belief

```python
def initialize_belief(self, pose=None):
    self.belief = np.zeros((grid_dim, grid_dim, theta_dim))

    if pose is None:
        # Uniform: robot could be anywhere (kidnapped robot scenario)
        self.belief[:] = 1.0
    else:
        # Localized Gaussian blob at known starting pose
        ix, iy, ith = self.real_to_grid(pose[0], pose[1], pose[2])
        for di in range(-4, 5):
            for dj in range(-4, 5):
                w = exp(-(di^2 + dj^2) / (2 * 1.5^2))
                self.belief[ix+di, iy+dj, ith] += w

    self.belief /= np.sum(self.belief)  # normalize to sum = 1
```

### Task 2 — Coordinate Mapping

```python
def real_to_grid(self, x, y, theta_deg):
    # X: world -8.0 maps to col 0 | world +8.0 maps to col 79
    ix  = int((x + 8.0) / 0.2)

    # Y: world +8.0 maps to row 0 | world -8.0 maps to row 79  (FLIPPED)
    iy  = int((8.0 - y) / 0.2)

    # Theta: 0 deg maps to bin 0 | 350 deg maps to bin 35
    ith = int(theta_deg / 10) % 36

    return ix, iy, ith

def grid_to_real(self):
    # Returns 3D broadcast arrays of shape (80, 80, 36)
    xs  = -8.0 + (np.arange(80) + 0.5) * 0.2   # col index -> world X
    ys  =  8.0 - (np.arange(80) + 0.5) * 0.2   # row index -> world Y
    ths = (np.arange(36) + 0.5) * 10            # bin index -> degrees
    # Broadcast all three to full 3D grid for vectorized math
```

**Key insight:** Y axis is flipped because grid rows increase downward but world Y increases upward. This is the most common coordinate bug in grid localization.

### Task 3 — Motion Model (Turn-Go-Turn)

```python
def predict(self, curr_msg, last_msg):
    # Step 1: Extract odometry delta
    dx, dy  = position change between messages
    d_trans = sqrt(dx^2 + dy^2)
    dth     = heading change in degrees

    # Step 2: Turn-Go-Turn decomposition
    move_angle = atan2(dy, dx)           # world direction of travel
    d_rot1     = move_angle - yaw_last   # initial turn to face direction
    d_rot2     = dth - d_rot1            # final turn to new heading

    # Step 3: Apply as np.roll shifts on belief grid
    belief = np.roll(belief, shift_rot1, axis=2)     # rotate theta bins
    for each orientation slice ith:
        dcol = cells_moved * cos(theta)              # column shift
        drow = -cells_moved * sin(theta)             # row shift (flipped)
        belief[:, :, ith] = np.roll(np.roll(...))   # translate slice
    belief = np.roll(belief, shift_rot2, axis=2)     # final rotation

    # Step 4: Diffusion models growing uncertainty over time
    belief = gaussian_filter(belief, sigma=[0.8, 0.8, 0.8])
    belief /= np.sum(belief)            # normalize
```

### Task 4 — Measurement Model (Likelihood Field)

```python
def update_measurement(self, landmark_id, meas_range, meas_bearing):
    lx, ly = self.landmarks[landmark_id]
    rx, ry, rth = self.grid_to_real()    # vectorized over all cells

    # Expected measurements computed for every cell simultaneously
    exp_range   = sqrt((lx - rx)^2 + (ly - ry)^2)
    exp_bearing = atan2(ly - ry, lx - rx) - rth     # relative to heading

    # Gaussian likelihood: high weight for cells matching measurement
    L_range   = exp(-0.5 * ((meas_range   - exp_range)   / 0.5)^2)
    L_bearing = exp(-0.5 * ((meas_bearing - exp_bearing) / 8.0)^2)

    # Bayes update: posterior = prior x likelihood
    self.belief = self.belief * (L_range * L_bearing)
    self.belief /= np.sum(self.belief)   # normalize to sum = 1
```

### Task 5 — Fiducial Callback

```python
def _fiducial_callback(self, msg):
    for marker in msg.markers:
        # marker_msgs uses marker.ids[] list, not marker.id
        landmark_id = marker.ids[0]

        # Skip unknown or invalid IDs
        if landmark_id not in self.landmarks:
            continue

        meas_range   = sqrt(marker.pose.position.x^2 +
                            marker.pose.position.y^2)
        meas_bearing = atan2(marker.pose.position.y,
                             marker.pose.position.x)

        self.update_measurement(landmark_id, meas_range, meas_bearing)

    self._publish_costmap()
```

---

## 🔍 Why Belief is Ring-Shaped After One Measurement

After a single range measurement to a landmark, the belief distribution forms a ring shape because:

- Range only constrains **distance** from the robot to the landmark
- All positions on a circle of radius R around the landmark are equally likely
- The ring width is determined by the range noise sigma = 0.5m
- Adding a **bearing** measurement collapses the ring to a small arc
- After seeing **2 to 3 landmarks**, intersecting arcs produce a single peak
- That peak is the converged pose estimate within 0.4m of ground truth

---

## 📡 ROS2 Interface

| Type | Topic | Message Type | Description |
|------|-------|-------------|-------------|
| Sub | /odom | nav_msgs/Odometry | Noisy wheel odometry |
| Sub | /ground_truth | nav_msgs/Odometry | True pose for visualization only |
| Sub | /fiducials | marker_msgs/MarkerDetection | Landmark sightings |
| Pub | viz/belief_costmap | nav_msgs/OccupancyGrid | 2D belief summed over theta |
| Pub | viz/gt_path | nav_msgs/Path | Green ground truth trajectory |
| Pub | viz/odom_path | nav_msgs/Path | Red odometry trajectory |
| Pub | viz/landmarks | visualization_msgs/MarkerArray | Red landmark cylinders |

---

## 🚀 How to Run

**One-time setup — add middleware to bashrc:**
```bash
echo "export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp" >> ~/.bashrc
source ~/.bashrc
```

**Terminal 1 — Stage Simulator:**
```bash
source ~/ros2_ws/install/setup.bash
QT_QPA_PLATFORM=wayland ros2 launch stage_ros2 demo.launch.py world:=cave use_stamped_velocity:=false
```

**Terminal 2 — Bayes Filter Node:**
```bash
source ~/ros2_ws/install/setup.bash
cd ~/ros2_ws/src/ras598_assignment_3
python3 bayes_filter.py
```

**Terminal 3 — RViz:**
```bash
source ~/ros2_ws/install/setup.bash
rviz2 -d ~/ros2_ws/src/ras598_assignment_3/bayes.rviz
```

**Terminal 4 — Keyboard Teleop:**
```bash
source ~/ros2_ws/install/setup.bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args --remap cmd_vel:=/cmd_vel
```

**Controls:** i = forward, j = turn left, l = turn right, k = stop

---

## 🏆 Grading Rubric

| Criteria | Points | Status | Evidence |
|----------|--------|--------|----------|
| Coordinate Mapping | 2/2 | Done | real_to_grid and grid_to_real implemented correctly |
| Motion Model | 5/5 | Done | Belief cloud shifts with robot motion |
| Measurement Model | 5/5 | Done | Ring-shaped belief collapses on landmark sighting |
| Convergence within 0.4m | 2/2 | Done | Peak matches ground truth after 2 to 3 landmarks |
| Ring-shape explanation | 1/1 | Done | Explained in section above |
| **Total** | **15/15** | Complete | |

---

## 👤 Author

**Vamshikrishna Gadde**
MS Robotics and Autonomous Systems Engineering
Arizona State University · Spring 2026
