"""MATLAB's global random stream (rand), bit for bit.

In a fresh MATLAB session the global stream is the Mersenne twister
mt19937ar with MATLAB seed 0, which MATLAB maps to the reference seed 5489
(init_genrand(5489)). rand returns 53-bit doubles built from two 32-bit
outputs exactly as the reference genrand_res53 does:

    a = genrand_int32() >> 5;  b = genrand_int32() >> 6
    u = (a * 67108864.0 + b) / 9007199254740992.0

numpy's legacy RandomState(seed).random_sample uses the same seeding
(init_genrand for an integer seed) and the same formula, so it gives the same
doubles. A matrix rand(m, n) is filled in column-major order from the same
sequence, and consecutive calls continue the sequence.

The legacy normal generator that ffGn_2018.m reseeds on every synapse call
(randn('seed', 37), MATLAB's 'v4' generator) is separate: it does not
advance or reset the global stream.

Verified bit for bit against MATLAB R2025b (fresh sessions, both with
-singleCompThread and multithreaded); see python/tests/test_mlrand.py and
results/parity/an-model/NOTES.md for the counts.

Not covered: MATLAB documents rand as drawing from the open interval (0, 1).
genrand_res53 returns exactly 0.0 with probability 2**-53 per draw; whether
MATLAB would redraw in that case is unknown (never observed).
"""
import numpy as np

__all__ = ['MatlabGlobalStream', 'MATLAB_DEFAULT_SEED']

#: init_genrand seed of MATLAB's default stream (rng('default'), seed 0).
MATLAB_DEFAULT_SEED = 5489


class MatlabGlobalStream:
    """MATLAB's global stream (mt19937ar), as rand sees it.

    MatlabGlobalStream() starts where a fresh MATLAB session starts.
    ``seed`` is the init_genrand seed (MATLAB's seed 0 corresponds to 5489).

    rand(n) returns the next n doubles as a 1-D float64 array, like
    MATLAB's rand(1, n). ``ndraws`` counts the doubles drawn so far.
    getstate()/setstate() checkpoint and restore the stream exactly.
    """

    def __init__(self, seed=MATLAB_DEFAULT_SEED):
        self.seed = int(seed)
        self._rs = np.random.RandomState(self.seed)
        self.ndraws = 0

    def rand(self, n):
        """Next n doubles of the stream (MATLAB rand(1, n))."""
        n = int(n)
        if n < 0:
            raise ValueError('n must be >= 0')
        out = self._rs.random_sample(n)
        self.ndraws += n
        return out

    def rand_matrix(self, m, n):
        """MATLAB rand(m, n): the next m*n doubles in column-major order."""
        return self.rand(int(m) * int(n)).reshape((int(n), int(m))).T

    def __call__(self, n):
        return self.rand(n)

    def advance(self, n, chunk=1 << 20):
        """Skip n doubles (the same as drawing and discarding them)."""
        n = int(n)
        while n > 0:
            k = min(n, chunk)
            self.rand(k)
            n -= k

    def getstate(self):
        """A picklable snapshot: generator key, position and draw count."""
        name, key, pos, has_gauss, cached = self._rs.get_state(legacy=True)
        return {'seed': self.seed, 'key': np.array(key, dtype=np.uint32, copy=True),
                'pos': int(pos), 'ndraws': int(self.ndraws)}

    def setstate(self, state):
        """Restore a snapshot from getstate()."""
        key = np.asarray(state['key'], dtype=np.uint32)
        if key.shape != (624,):
            raise ValueError('state key must have 624 words')
        self._rs.set_state(('MT19937', key, int(state['pos']), 0, 0.0))
        self.seed = int(state.get('seed', self.seed))
        self.ndraws = int(state['ndraws'])

    def __repr__(self):
        return 'MatlabGlobalStream(seed=%d, ndraws=%d)' % (self.seed, self.ndraws)
