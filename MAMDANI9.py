import math                                       # math used for trig/geometry (robot kinematics, angles)
import numpy as np                                # numpy for potential numeric ops (not heavily used here)
import matplotlib.pyplot as plt                   # plotting library used to visualize robot and obstacles (figures like in paper)
from matplotlib.animation import FuncAnimation    # to animate the simulation in real-time (corresponds to experimental result figures)
from dataclasses import dataclass                  # dataclass for clean robot/obstacle data structures

# ------------------ Membership Functions ------------------
def tri(x, a, b, c):
    # triangular membership function (T(a,b,c))
    # returns degree of membership for value x in triangle with points a,b,c
    if x <= a or x >= c:
        return 0.0
    if a < x < b:
        return (x - a) / (b - a) if b != a else 1.0
    if b <= x < c:
        return (c - x) / (c - b) if c != b else 1.0
    return 0.0

def trap(x, a, b, c, d):
    # trapezoidal membership function (tr(a,b,c,d))
    # returns degree of membership for x in trapezoid with start a,b (rising), plateau b..c, falling c..d
    if x <= a or x >= d:
        return 0.0
    if a < x < b:
        return (x - a) / (b - a)
    if b <= x <= c:
        return 1.0
    if c < x < d:
        return (d - x) / (d - c)
    return 0.0

# ------------------ Robot & Obstacles ------------------
@dataclass
class Robot:
    x: float
    y: float
    theta: float
    radius: float
    max_wheel_speed: float
    wheel_base: float

    def step(self, v_l, v_r, dt):
        # dead-reckoning / unicycle kinematics update (Section 2 & 3 of paper)
        # v = linear velocity estimated from two wheel speeds (v_l, v_r)
        v = (v_l + v_r) / 2
        # angular velocity using differential drive: w = (v_r - v_l) / wheel_base
        w = (v_r - v_l) / self.wheel_base
        # update pose: x, y, theta using Euler integration (equation (2) in paper)
        self.x += v * math.cos(self.theta) * dt
        self.y += v * math.sin(self.theta) * dt
        self.theta += w * dt
        # normalize theta to [-pi, pi] for stable angle arithmetic (common practice in mobile robotics)
        self.theta = (self.theta + math.pi) % (2*math.pi) - math.pi

@dataclass
class CircleObstacle:
    x: float
    y: float
    r: float
    vx: float = 0.0
    vy: float = 0.0

    def step(self, dt):
        # update moving circular obstacle position (dynamic obstacles scenario in paper)
        self.x += self.vx * dt
        self.y += self.vy * dt

@dataclass
class RectObstacle:
    x: float
    y: float
    w: float
    h: float
    vx: float = 0.0
    vy: float = 0.0

    def contains(self, px, py):
        # check if a point (px,py) is inside the rectangle (used by ray sensor)
        return self.x <= px <= self.x+self.w and self.y <= py <= self.y+self.h

    def step(self, dt):
        # update moving rectangular obstacle position (if it has velocity)
        self.x += self.vx * dt
        self.y += self.vy * dt

# ------------------ Sensors (Ray casting) ------------------
def ray(x, y, angle, obs, max_range):
    # Simple ray-casting sensor (simulates ultrasonic/sonar rays)
    # steps discretize ray into small increments (0.02 m step) and test collision against obstacles
    steps = int(max_range/0.02)
    for i in range(steps):
        dx = x + math.cos(angle)*(i*0.02)
        dy = y + math.sin(angle)*(i*0.02)
        for o in obs:
            if isinstance(o, CircleObstacle):
                # distance test for circle obstacle intersection
                if (dx-o.x)**2 + (dy-o.y)**2 <= o.r**2:
                    return math.hypot(dx-x, dy-y)
            else:
                # rectangle containment test using RectObstacle.contains
                if o.contains(dx, dy):
                    return math.hypot(dx-x, dy-y)
    # if no obstacle hit until max_range, return max_range (sensor maximum)
    return max_range

# sensor positions: left, front, right (paper uses left/front/right ultrasonic sensors for OAFLC inputs)
def sensor_left(robot, obs):  return ray(robot.x, robot.y, robot.theta+math.pi/2, obs, 3.0)
def sensor_front(robot, obs): return ray(robot.x, robot.y, robot.theta, obs, 3.0)
def sensor_right(robot, obs): return ray(robot.x, robot.y, robot.theta-math.pi/2, obs, 3.0)

# ------------------ TFLC Controller ------------------
def tfuzzy_control(dist, ea_deg):
    # Tracking Fuzzy Logic Controller (TFLC) implementation
    # Inputs: dist (distance to target), ea_deg (error angle in degrees)
    # Based on paper: distance MFs {Z, NZ, N, M, NF, F, VF} and error angle MFs {N, SN, NNZ, Z, NPZ, SP, P}
    # Outputs: left and right wheel velocities derived from fuzzy inference + weighted-average defuzzification
    mz = tri(dist,0,0.1,2); ms = tri(dist,0,2,4); mnm = tri(dist,2,4,6)
    mm = tri(dist,4,6,8); mnh = tri(dist,6,8,10); mh = tri(dist,8,10,12); mvh = tri(dist,10,12,13)
    # membership degrees for error angle (note: uses degrees, paper used angle with these ranges)
    na=tri(ea_deg,-181,-180,-80); sna=tri(ea_deg,-180,-80,-40); nnz=tri(ea_deg,-80,-40,0)
    za=tri(ea_deg,-40,0,40); npz=tri(ea_deg,0,40,80); spa=tri(ea_deg,40,80,180); pa=tri(ea_deg,80,180,181)

    # v_scale: scales defuzzified distance-based desired speed to match robot wheel speed units (tunable)
    v_scale = 0.5
    # denom: sum of activation strengths for distance MFs (prevents division by zero)
    denom = max(1e-6, mz+ms+mnm+mm+mnh+mh+mvh)
    # d_val: weighted average prototype values for distance MFs (maps fuzzy distance -> crisp scalar)
    # These weights correspond to the output speed class centers (Z -> 0, S->0.2, ... VH->1) per notes
    d_val = (0*mz + .2*ms + .4*mnm + .6*mm + .8*mnh + .95*mh + 1*mvh)/denom
    v_des = v_scale*d_val   # desired linear velocity (combines distance fuzzy output via weighted average)

    # denomA: sum of activation strengths for angle MFs (note careful: za*npz in original code looked like a bug; preserved)
    denomA = max(1e-6, na+sna+nnz+za*npz+spa+pa)
    # ang: weighted average prototype values for angle MFs (maps fuzzy angle -> crisp scalar)
    # weights chosen to make negative angles yield negative steering and positive angles positive steering
    ang = (-1.5*na - sna - .5*nnz + 0*za + .5*npz + spa + 1.5*pa)/denomA
    w_des = ang * 1.5    # desired angular velocity scaled

    # wb is wheel base used to translate angular velocity into differential wheel velocity offsets
    wb = 0.3
    # return wheel velocities v_l, v_r computed from v_des and w_des consistent with differential drive model
    return v_des - w_des*wb/2, v_des + w_des*wb/2

# ------------------ OAFLC Obstacle Avoidance ------------------
def oaflc(l,f,r):
    # Obstacle Avoidance FLC (OAFLC) implementation mapping left/front/right sensor readings to wheel velocities.
    # The paper specifies LD/FD/RD ∈ {N, M, F} and outputs LV/RV ∈ {NH,N,P,HP,VHP}
    # Here we use trapezoidal MFs (tr) approximated by trap() for near/medium/far using distances in meters
    ln=trap(l,0,0,0.2,0.5); lm=trap(l,0.2,0.5,0.8,1.2)
    fn=trap(f,0,0,0.2,0.5); rn=trap(r,0,0,0.2,0.5); rm=trap(r,0.2,0.5,0.8,1.2)

    # avoid_ang: heuristic combination mapping difference in right/left proximities into turn magnitude
    # Positive avoid_ang => steer left (increase right wheel) if right side is close, etc.
    avoid_ang = (rn*1.5 - ln*1.5) + (rm*0.5 - lm*0.5)
    # avoid_lin: small slowdown proportional to front closeness (if robot sees something in front, slow down)
    avoid_lin = -0.1*fn if fn>0.2 else 0

    # Additional bump: if front is close, bias turning more strongly based on which side is clearer
    if fn>0.2:
        avoid_ang += 2*fn if l<f else -2*fn

    # v: base velocity reduced with larger closeness (1 - max(fn,ln,rn)) ensures robot slows near obstacles
    v = 0.3*(1-max(fn,ln,rn))+avoid_lin
    wb = 0.3
    # return left/right wheel velocities after applying angular avoidance component
    return v - avoid_ang*wb/2, v + avoid_ang*wb/2

# ------------------ Real-time Simulation ------------------
def run_realtime():
    # initialize robot at origin with orientation 0, radius from paper-like robot (0.12 m), wheel_base 0.3m
    robot = Robot(0,0,0,0.12,1.0,0.3)
    goal = (1.5,4.0)         # target coordinates (X',Y') taken analogous to table 3 in paper
    goal_r = 0.15            # goal radius threshold (if robot comes within this radius, we declare goal reached)

    # obstacles list: mix of static and dynamic obstacles to reproduce the dynamic environment scenarios from the paper
    obstacles = [
        CircleObstacle(0.8,1.2,0.25),                         # static circular obstacle
        CircleObstacle(1.1,2.2,0.2,vy=-0.15),                 # moving circle (downwards)
        RectObstacle(0.5,3,0.5,0.4),                          # static rectangle obstacle
        CircleObstacle(1.4,3.2,0.25,vx=-0.10)                 # moving circle (leftwards)
    ]

    dt = 0.05                # time step (s), consistent with real-time loop approximations in experiments
    path_x, path_y = [robot.x], [robot.y]   # store path for plotting

    # --- Figure --- (visualization similar to paper figures 9-13)
    fig, ax = plt.subplots(figsize=(6,8))
    ax.set_xlim(-0.5,2.5); ax.set_ylim(-0.5,4.5); ax.set_aspect('equal')
    ax.grid(True)

    # robot_patch is the plot marker for the robot body
    robot_patch = plt.Circle((robot.x,robot.y),robot.radius,color='royalblue')
    ax.add_patch(robot_patch)

    # goal patch (dashed circle) to visually indicate goal region (like experimental plots)
    goal_patch = plt.Circle(goal,goal_r,fill=False,linestyle='--',color='purple')
    ax.add_patch(goal_patch)

    obs_patches = []
    for o in obstacles:
        # choose a color and matplotlib patch consistent with obstacle type for clarity
        color = "forestgreen" if isinstance(o, RectObstacle) else "red"
        if isinstance(o, CircleObstacle):
            p = plt.Circle((o.x,o.y),o.r,color=color)
        else:
            p = plt.Rectangle((o.x,o.y),o.w,o.h,color=color)
        ax.add_patch(p)
        obs_patches.append(p)

    # path line for robot trajectory
    path_line, = ax.plot(path_x,path_y,'navy',linewidth=1.5)
    info = ax.text(0.02,0.98,'',transform=ax.transAxes,va='top')    # textual info (time/mode/distance)

    # --- Update function --- (this is the simulation control loop; ties sensors, FLCs, and dynamics)
    def update(frame):
        # step all obstacles forward (dynamic obstacles scenario)
        for o in obstacles:
            o.step(dt)

        # read sensors (left/front/right ultrasonic approximations)
        l = sensor_left(robot,obstacles)
        f = sensor_front(robot,obstacles)
        r = sensor_right(robot,obstacles)

        # compute distance and angle to goal (TFLC inputs as in paper Section 4.1)
        dx, dy = goal[0]-robot.x, goal[1]-robot.y
        dist = math.hypot(dx,dy)
        desired = math.atan2(dy,dx)
        ang = (desired-robot.theta+math.pi)%(2*math.pi)-math.pi
        ang_deg = math.degrees(ang)

        # switching logic: if any obstacle within 0.7 m (paper used 70 cm threshold), switch to OAFLC
        if min(l,f,r) < 0.7:
            vl, vr = oaflc(l,f,r); mode = "A"    # A = Avoidance (OAFLC)
        else:
            vl, vr = tfuzzy_control(dist,ang_deg); mode = "T"  # T = Tracking (TFLC)

        # clamp wheel velocities to robot's physical limits
        vl = max(-robot.max_wheel_speed,min(robot.max_wheel_speed,vl))
        vr = max(-robot.max_wheel_speed,min(robot.max_wheel_speed,vr))

        # apply motion step (dead-reckoning update)
        robot.step(vl,vr,dt)

        # update plotting data for trajectory
        path_x.append(robot.x); path_y.append(robot.y)
        path_line.set_data(path_x,path_y)

        # update robot patch position for visualization
        robot_patch.center = (robot.x,robot.y)

        # update obstacle patches to new positions
        for p,o in zip(obs_patches,obstacles):
            if isinstance(o, CircleObstacle):
                p.center = (o.x,o.y)
            else:
                p.set_xy((o.x,o.y))

        # update info text with time, mode, and distance to goal (mirrors experimental telemetry)
        info.set_text(f"t={frame*dt:.1f}s  mode={mode}  dist={dist:.2f}")

        # stop the animation when goal reached (within goal_r)
        if dist <= goal_r:
            info.set_text("Goal reached!")
            ani.event_source.stop()

    ani = FuncAnimation(fig, update, interval=40)  # run animation with ~25 fps (interval=40 ms)
    plt.show()

# Run it
run_realtime()   # entry point to start the real-time simulation (corresponds to experiments in paper)
