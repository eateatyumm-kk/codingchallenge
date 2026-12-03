import numpy as np

def make_lattice (L, mode = "random", rng=None):
    """
    An L x L lattice of spins (+1 or -1) is created.

    when mode = "random"      : each spin is +1 or -1, with equal probability
                "up"          : every spin is +1
                "down"        : every spin is -1
                "alternating" : checkerboard pattern of +1 and -1
    rng = optional numpy random generator so that random lattices can be reproduced with a seed.
    Returns the lattice as a 2D numpy array.
    """

    if mode == "random":
        if rng is None:
            lattice = np.random.choice([-1,1], size=(L,L))
        else:
            lattice = rng.choice([-1,1], size=(L,L))
    elif mode == "up":
        lattice = np.ones((L, L), dtype=int)
    elif mode == "down":
        lattice = -np.ones((L, L), dtype=int)
    elif mode == "alternating":
        i, j = np.indices((L, L))
        lattice = np.where((i + j) % 2 == 0, 1, -1)
    else :
        raise ValueError("Invalid mode. Choose from 'random', 'up', 'down', or 'alternating'.")
    return lattice


def calc_E_e(lattice, J=1.0, h=0.0):
    """
    Calculate the total energy E using Eq. 1 and the energy per spin e = E/N using Eq. 2.
    Each spin is multiplied by the spin below it and the spin to its right. Thus, every nearest-neighbour pair is counted once.
    np.roll applies the periodic boundary conditions as it wraps the edges around.
    Returns E,e.
    """
     
    down = np.roll(lattice, -1, axis=0)
    right = np.roll(lattice, -1, axis=1)
    pair_sum = np.sum(lattice * down) + np.sum(lattice * right)
    E = -J * pair_sum - h * np.sum(lattice)
    e = E/lattice.size
    return E, e


def calc_M_m(lattice):
    """
    Calculate the total magnetisation M (sum of all spins) and the magnetisation per spin m = M/N using Eq. 2.
    Returns M, m.
    """

    M = np.sum(lattice)
    m = M/lattice.size
    return M, m


def calc_flip_E (lattice, i, j, J=1.0, h=0.0):
    """
    Calculate the energy change if the spin at row i, column j is flipped:
    E_flip = 2 * J * s * (sum of 4 nearest neighbours) + 2 * h * s
    The neighbours use % L so spins on the edges wrap around, which satisfies the periodic boundary conditions.
    Returns E_flip.
    """

    L = lattice.shape[0]
    up = lattice[(i-1)% L,j] 
    left = lattice[i, (j-1)% L]
    down = lattice[(i+1)% L,j]
    right = lattice[i, (j+1)% L]

    nn_sum = (up + left + down + right)
    # note : 2 * h * lattice[i,j] is optional 
    E_flip = 2 * J * lattice[i,j] * nn_sum + 2 * h * lattice[i,j]
    return E_flip


def run_sweep(s, T, num_sweeps, J=1.0, h=0.0, rng=None):
    """
    Run a given number of Monte Carlo sweeps (num_sweeps) at temperature T using the Metropolis-Hastings algorithm.
    In each sweep, every spin is considered for a flip once. If E_flip <= 0, the flip is always accepted.
    When E_flip > 0, it flips with the probability exp(-E_flip / T).
    e and m are recorded at the start and after every sweep.
    Returns the final lattice, the list of m values, and the list of e values.
    """

    if rng is None:
        rng = np.random.default_rng()
    
    L = s.shape[0]  
    plots_m = []
    plots_e = []

    _, e0 = calc_E_e(s, J, h)
    _, m0 = calc_M_m(s)
    plots_e.append(e0)
    plots_m.append(m0)

    for _ in range(num_sweeps):
        for r in range(L):
            for c in range(L):

                E_flip = calc_flip_E(s, r, c, J, h)
                if E_flip <= 0:
                    s[r, c] *= -1
                elif rng.random() <= np.exp(-E_flip / T):
                    s[r, c] *= -1

        _, test_e = calc_E_e(s, J, h)
        _, test_m = calc_M_m(s)   
    
        plots_m.append(test_m)
        plots_e.append(test_e)

    return s, plots_m, plots_e
