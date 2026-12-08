
#CLIMATE 410 Lab 5: Groundwater contamination

#Goal: estimate how long a dioxane plume takes to reach the town well, and how uncertain that time is.

#Method (from lecture):
#1. Solve Laplace's equation for fluid potential phi with fixed (Dirichlet) edges, using finite differences (average of 4 neighbors, repeated).
#2. Darcy's law: u = -(K/g) dphi/dx, v = -(K/g) dphi/dy
#3. Follow a particle from the spill: x(t+dt) = x(t) + dt*u, same for y, interpolating u and v to the particle position.
#4. Validate, then test how the answer changes (K, grid, edges, spill).


import numpy as np
import matplotlib.pyplot as plt

g= 9.81                 #m/s^2
year=86400* 365.25    #seconds in a year


def solve_field(dxg, bc):
    '''Solve for phi on a grid with spacing dxg (km).
    bc= "flat" holds edge values constant past the last well,
    bc= "extrapolate" continues the trend past the last well.'''
    xs= np.arange(0, 20 + dxg/2, dxg)
    ys= np.arange(0, 10 + dxg/2, dxg)
    nx= len(xs)
    ny= len(ys)
    f= np.zeros((ny, nx))

    if bc == "flat":
        left_y, left_p = [0, 3, 6, 8], [967, 985, 1000, 990]
        right_y, right_p = [1, 4, 9], [965, 995, 970]
    else:
        left_y, left_p = [0, 3, 6, 8, 10], [967, 985, 1000, 990, 980]
        right_y, right_p = [0, 1, 4, 9, 10], [955, 965, 995, 970, 965]

    #edges of the domain
    f[:, 0]= np.interp(ys, left_y, left_p)
    f[:, nx - 1]= np.interp(ys, right_y, right_p)
    f[0, :]= np.linspace(f[0, 0], f[0, nx - 1], nx)
    f[ny - 1, :]= np.linspace(f[ny - 1, 0], f[ny - 1, nx - 1], nx)

    #starting guess for the inside
    f[1:ny - 1, 1:nx - 1]= 980

    #keep averaging neighbors until nothing changes much
    for count in range(200000):
        biggest_change=0.0
        for j in range(1, ny - 1):
            for i in range(1, nx - 1):
                new_value= (f[j+1, i] + f[j-1, i] + f[j, i+1] + f[j, i-1])/4
                change= abs(new_value - f[j, i])
                if change > biggest_change:
                    biggest_change = change
                f[j, i]= new_value
        if biggest_change < 1e-6:
            break
    return xs, ys, f


def track(xs, ys, f, dxg, K, sx, sy, dt):
    '''Follow a particle from (sx, sy) km. Returns time (s), a result
    message, the final x and y, and the path.'''
    nx=len(xs)
    ny=len(ys)

    #slope of phi in meters, then Darcy's law
    dphi_dy, dphi_dx = np.gradient(f, dxg * 1000, dxg * 1000)
    u = -(K / g) * dphi_dx
    v = -(K / g) * dphi_dy

    px=sx
    py=sy
    t=0.0
    path_x=[px]
    path_y=[py]

    for n in range(5000000):
        #which grid square is the particle in?
        i= min(max(int(px / dxg), 0), nx - 2)
        j= min(max(int(py / dxg), 0), ny - 2)
        fx= (px - xs[i]) / dxg
        fy= (py - ys[j]) / dxg

        #weighted average of the four corners
        u_here= ((1 - fx) * (1 - fy) * u[j, i] + fx * (1 - fy) * u[j, i+1]
                  + (1 - fx) * fy * u[j+1, i] + fx * fy * u[j+1, i+1])
        v_here= ((1 - fx) * (1 - fy) * v[j, i] + fx * (1 - fy) * v[j, i+1]
                  + (1 - fx) * fy * v[j+1, i] + fx * fy * v[j+1, i+1])

        #forward Euler step (velocity in m/s, position in km)
        px= px + dt * u_here/1000
        py= py + dt * v_here/1000
        t= t + dt
        path_x.append(px)
        path_y.append(py)

        if py <= 0 and 7 <= px <= 15:
            return t, "reached the well", px, py, path_x, path_y
        if px < 0 or px > 20 or py < 0 or py > 10:
            return t, "missed the well", px, py, path_x, path_y
    return t, "did not finish", px, py, path_x, path_y


# STEP 1 AND 2: potential field and baseline run 
dxg= 0.5
K= 0.1
spill_x= 2.5
spill_y= 7.5
dt = 86400.0/4         #a quarter of a day, in seconds

xs, ys, phi = solve_field(dxg, "flat")
print("Potential min and max:", phi.min(), phi.max())

t_end, result, fx_end, fy_end, path_x, path_y = track(xs, ys, phi, dxg, K, spill_x, spill_y, dt)
print("Baseline (K = 0.1):", t_end / year, "years,", result)

#plot the field, the flow arrows and the particle path
dphi_dy, dphi_dx = np.gradient(phi, dxg * 1000, dxg * 1000)
u= -(K/g) * dphi_dx
v= -(K/g) * dphi_dy

plt.figure()
plt.contourf(xs, ys, phi, 20)
plt.colorbar(label="Potential (m^2/s^2)")
plt.quiver(xs[::2], ys[::2], u[::2, ::2], v[::2, ::2], color="white")
plt.plot(path_x, path_y, "r-", linewidth=2, label="Particle path")
plt.plot(spill_x, spill_y, "*", color="gold", markersize=15, markeredgecolor="k", label="Spill")
plt.plot([7, 15], [0, 0], "w-", linewidth=5, label="Town well")
plt.xlabel("Easting (km)")
plt.ylabel("Northing (km)")
plt.title("Potential, flow, and particle path (K = 0.1)")
plt.legend()
plt.show()


# STEP 3: validation against a hand calculation
#Fake field where phi drops in a straight line going east.
#Then the speed is constant and time = distance / speed.
test_slope = -0.002      #m^2/s^2 per meter
fake = np.zeros_like(phi)
for i in range(len(xs)):
    fake[:, i] =1000 + test_slope * xs[i] * 1000

speed_by_hand= (K/g) * abs(test_slope)
time_by_hand= (20 - spill_x) * 1000/ speed_by_hand
t_test, r_test, fx_test, fy_test, px_test, py_test= track(xs, ys, fake, dxg, K, spill_x, spill_y, dt)

print("Validation by hand:   ", time_by_hand / year, "years")
print("Validation by tracker:", t_test / year, "years")
print("Percent difference:", 100 * abs(t_test - time_by_hand) / time_by_hand)


#STEP 4: time step check
print("Time step check (K = 0.1)")
for dt_test in [5 * 86400, 86400, 86400/4, 86400/10]:
    t_dt, r_dt, a, b, c, d=track(xs, ys, phi, dxg, K, spill_x, spill_y, dt_test)
    print("  dt =", dt_test / 86400, "days ->", t_dt / year, "years")


#STEP 5: range of K
print("Range of K")
for K_test in [0.05, 0.1, 0.2]:
    t_k, r_k, a, b, c, d = track(xs, ys, phi, dxg, K_test, spill_x, spill_y, dt)
    print("  K =", K_test, "->", t_k / year, "years,", r_k)


# STEP 6: grid spacing
print("Grid spacing (K = 0.1)")
for dx_test in [1.0, 0.5, 0.25]:
    xg, yg, fg =solve_field(dx_test, "flat")
    t_g, r_g, a, b, c, d = track(xg, yg, fg, dx_test, K, spill_x, spill_y, dt)
    print("  dx =", dx_test, "km ->", t_g / year, "years,", r_g)


#STEP 7: edge assumption
print("Edge assumption (K = 0.1)")
for bc in ["flat", "extrapolate"]:
    xb, yb, fb =solve_field(dxg, bc)
    t_b, r_b, x_b, y_b, c, d = track(xb, yb, fb, dxg, K, spill_x, spill_y, dt)
    print("  ", bc, "->", t_b / year, "years,", r_b, ", final x =", x_b)


#STEP 8: spill location
print("Spill location (K = 0.1)")
for sx, sy in [(2.5, 7.5), (2.0, 7.5), (3.0, 7.5), (2.5, 7.0), (2.5, 8.0)]:
    t_s, r_s, x_s, y_s, c, d =track(xs, ys, phi, dxg, K, sx, sy, dt)
    print("  start (", sx, ",", sy, ") ->", t_s / year, "years,", r_s)