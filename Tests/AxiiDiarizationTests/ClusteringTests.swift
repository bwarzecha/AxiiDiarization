// Tests for AHC clustering with centroid linkage.

import Testing
@testable import AxiiDiarization

@Suite("Clustering")
struct ClusteringTests {

    // MARK: - Basic behavior

    @Test("Single embedding returns single cluster")
    func singleEmbedding() {
        let embs: [[Float]] = [[1, 0, 0, 0]]
        let labels = Clustering.cluster(embeddings: embs, threshold: 0.5)
        #expect(labels == [0])
    }

    @Test("Empty input returns empty labels")
    func emptyInput() {
        let labels = Clustering.cluster(embeddings: [], threshold: 0.5)
        #expect(labels.isEmpty)
    }

    @Test("Two identical embeddings cluster together")
    func twoIdentical() {
        let embs: [[Float]] = [[1, 0, 0], [1, 0, 0]]
        let labels = Clustering.cluster(embeddings: embs, threshold: 0.5)
        #expect(labels[0] == labels[1])
    }

    @Test("Two orthogonal embeddings stay separate")
    func twoOrthogonal() {
        let embs: [[Float]] = [[1, 0, 0], [0, 1, 0]]
        let labels = Clustering.cluster(embeddings: embs, threshold: 0.5)
        #expect(labels[0] != labels[1])
    }

    // MARK: - Multi-cluster

    @Test("Three clusters from well-separated embeddings")
    func threeClusters() {
        // Three groups: near X-axis, near Y-axis, near Z-axis
        let embs: [[Float]] = [
            [1.0, 0.1, 0.0],   // group A
            [0.9, 0.15, 0.0],  // group A
            [0.0, 1.0, 0.1],   // group B
            [0.0, 0.9, 0.15],  // group B
            [0.0, 0.1, 1.0],   // group C
            [0.0, 0.15, 0.9],  // group C
        ]
        let labels = Clustering.cluster(embeddings: embs, threshold: 0.3)

        // Within-group should match
        #expect(labels[0] == labels[1])
        #expect(labels[2] == labels[3])
        #expect(labels[4] == labels[5])

        // Between-group should differ
        #expect(labels[0] != labels[2])
        #expect(labels[0] != labels[4])
        #expect(labels[2] != labels[4])
    }

    @Test("Labels are 0-indexed and contiguous")
    func labelsContiguous() {
        let embs: [[Float]] = [
            [1, 0, 0], [0.95, 0.05, 0],
            [0, 1, 0], [0.05, 0.95, 0],
        ]
        let labels = Clustering.cluster(embeddings: embs, threshold: 0.3)
        let unique = Set(labels).sorted()
        #expect(unique == [0, 1])
    }

    // MARK: - Threshold sensitivity

    @Test("High threshold merges everything into one cluster")
    func highThreshold() {
        let embs: [[Float]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        let labels = Clustering.cluster(embeddings: embs, threshold: 2.0)
        let unique = Set(labels)
        #expect(unique.count == 1)
    }

    @Test("Zero threshold keeps everything separate")
    func zeroThreshold() {
        let embs: [[Float]] = [[1, 0, 0], [0.99, 0.01, 0], [0, 1, 0]]
        let labels = Clustering.cluster(embeddings: embs, threshold: 0.0)
        let unique = Set(labels)
        #expect(unique.count == 3)
    }

    // MARK: - Normalization

    @Test("Unnormalized inputs produce same result as normalized")
    func unnormalizedInputs() {
        let embs: [[Float]] = [[10, 0, 0], [0, 10, 0]]
        let labels = Clustering.cluster(embeddings: embs, threshold: 0.5)
        // They're orthogonal regardless of magnitude
        #expect(labels[0] != labels[1])
    }

    @Test("Near-zero embedding is handled gracefully")
    func nearZeroEmbedding() {
        let embs: [[Float]] = [[1e-10, 1e-10, 1e-10], [1, 0, 0]]
        let labels = Clustering.cluster(embeddings: embs, threshold: 0.5)
        #expect(labels.count == 2)
    }
}
