import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import pdist, squareform

class SpectralGraphEmbedding:
    """
    Class to represent a Spectral Graph Embedding
    Following sklearn style
    For now, using dense matrix math. Won't scale to large graphs well.

    Usage:
    embed = SpectralGraphEmbedding()
    embed.fit(myGraph)
    coords = embed.getEmbedding()
    """

    def __init__(self, normalized=False, k=2, doScale=False, doSparse=True, seed=0):
        """
        Set up embedding options
        
        params:
            normalized - if true, use a normalized graph Laplacian
                         if false, use the standard graph Laplacian
            k - embedding dimension, in range [0, n-1]
            doScale - if true, then scale the embed coords by the
                      invsqrt of the evals
            seed - starting-vector seed for the sparse eigensolver, so eigsh is
                   bit-reproducible (its default v0 is random). Only affects the
                   convergence path, not the converged eigenpairs (~1e-15).
        """
        self.normalized = normalized
        self.embedding_dimension = k
        self.doScale = doScale
        self.doSparse = doSparse
        self.seed = seed

        self.reset_state()

    def reset_state(self):
        self.G = None                  # input graph
        self.L = None                  # Laplacian of G
        self.evals = None              # all eigenvalues of L
        self.evecs = None              # all eigenvecs of L
        self.embed = None              # n-by-k embedding matrix
        self.pairwise_distance = None  # n-by-n symmetric distance matrix

    def fit(self, G):
        """
        Given a graph, perform the spectral embedding computations.
        Store that info in state to be accessed later.
        """
        n = G.number_of_nodes()
        if self.embedding_dimension >= n:
            raise ValueError(
                f'embedding_dimension k={self.embedding_dimension} must be < n={n}; '
                f'maximum supported k for this graph is n-1={n - 1}'
            )
        if self.G is not None:
            self.reset_state()
        self.G = G

        self._compute_eigenspace()
        self._compute_embed_coords()
        self._compute_pairwise_distances()

    def getPairwiseDistances(self):
        return self.pairwise_distance

    def getEmbedding(self):
        return self.embed

    def getNodeCoord(self, node_index):
        return self.embed[node_index,:].flatten()

    def _compute_eigenspace(self):
        """
        Get the eigenspace of the Laplacian
        (Dense matrix math and full eigenfact for exploratory work only)
        (Will not scale past toy problems)
        """
        if self.doSparse:
            # sparse linAlg. Get L as a scipy.sparse CSR matrix
            if self.normalized:
                self.L = csr_matrix.asfptype(nx.normalized_laplacian_matrix(self.G))
            else:
                self.L = csr_matrix.asfptype(nx.laplacian_matrix(self.G))

            # Note for later: wrapping to a LinearOperator will trigger iterative 
            # inner linear solver instead of SparseLU. Maybe faster? Try default first.
            k = min(1 + self.embedding_dimension, self.G.number_of_nodes() - 1)
            ncv = min(3*k, self.G.number_of_nodes())
            # Seeded starting vector so eigsh is bit-reproducible. Its default v0
            # is a random vector, which leaves the converged eigenpairs unchanged
            # to ~1e-15 but makes them differ run-to-run -- and that jitter, fed
            # through the sampler and temperature selection, makes
            # temperature selection nondeterministic. The seed propagates from the
            # caller so a chosen seed controls this too. See spectral_utils.
            v0 = np.random.default_rng(self.seed).standard_normal(self.L.shape[0])
            self.evals, self.evecs = eigsh(self.L, k, which='LM', sigma=-1e-5, ncv=ncv, v0=v0)

        else:
            # for testing: dense linAlg
            if self.normalized:
                self.L = nx.normalized_laplacian_matrix(self.G).toarray()
            else:
                self.L = nx.laplacian_matrix(self.G).toarray()
            self.evals, self.evecs = np.linalg.eigh(self.L)

    def _compute_embed_coords(self):
        """
        The embedding coordinates are the first k eigenvectors
        (after throwing out the zero eigenvector)
        """
        k = self.embedding_dimension
        self.embed = self.evecs[:,1:k+1]
        if self.doScale:
            self.embed = np.power(self.evals[1:k+1], -0.5).reshape((1, k)) * self.embed

    def _compute_pairwise_distances(self):
        """
        Compute an n-by-n matrix of Euclidean distances between nodes,
        based on the embedding coordinates of those nodes.
        """
        self.pairwise_distance = squareform(pdist(self.embed))

    def numericsReport(self):
        # Check for numerical failures. Make a report.
        n = len(self.evals)
        w = 26
        print('-'*2*w)
        print('NUMERICS REPORT')
        print('Eigenvalues:', self.evals)
        print('[all quantities below should be very close to 0]')
        print('Null eigenpair:')
        print('   |lambda_0|'.ljust(w), ':',
            abs(self.evals[0]))
        v0 = self.evecs[:,0]
        if (not self.normalized): # This shouldn't necessarily be 0 in the normalized laplacian case
            print('  ||v0 - mean(v0)||'.ljust(w), ':',
                np.linalg.norm(v0 - np.mean(v0)))
            
        print('Eigenpair residuals:')
        print('  ||L*v - lambda*v||'.ljust(w), ':')
        for k in range(0, n):
            if self.doSparse:
                matvec = self.L.dot(self.evecs[:,k])
            else:
                matvec = np.dot(self.L, self.evecs[:,k])
            print(f'v_{k}'.rjust(w), ':', 
                np.linalg.norm(matvec - self.evals[k]*self.evecs[:,k]))
        
        if not self.doSparse:
            print('Reconstruction residual:')
            reconstructed_L = np.dot(self.evecs, np.dot(np.diag(self.evals), self.evecs.T))
            print('  ||V*Lambda*V.T - L||'.ljust(w), ':',
                np.linalg.norm(reconstructed_L - self.L))
        print('Evec orthnormality:')
        print('  ||V.T*V - I||'.ljust(w), ':', 
            np.linalg.norm(np.dot(self.evecs.T, self.evecs) - np.identity(self.evecs.shape[1])))
        print('-'*2*w)

if __name__ == '__main__':

    # demo runner code / test case
    embed = SpectralGraphEmbedding(normalized=False, k=10, doSparse=True)
    G = nx.gnp_random_graph(100, 0.2)
    embed.fit(G)

    print(embed.getEmbedding())
    
    embed.numericsReport()
