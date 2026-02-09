// Agglomerative Hierarchical Clustering with centroid linkage.
// Replaces scipy.cluster.hierarchy.linkage(method="centroid").

import MLX
import Foundation

public enum Clustering {
    /// Cluster embeddings using AHC with centroid linkage.
    /// - Parameters:
    ///   - embeddings: Array of embedding vectors (each normalized)
    ///   - threshold: Distance threshold for cutting the dendrogram
    /// - Returns: Cluster labels (0-indexed) for each embedding
    public static func cluster(
        embeddings: [[Float]], threshold: Float = 0.5
    ) -> [Int] {
        let n = embeddings.count
        guard n > 1 else { return n == 1 ? [0] : [] }

        // L2-normalize embeddings
        var normed = embeddings.map { vec -> [Float] in
            let norm = sqrt(vec.reduce(0) { $0 + $1 * $1 })
            let scale = max(norm, 1e-8)
            return vec.map { $0 / scale }
        }

        // Compute cosine distance matrix
        let dim = normed[0].count
        var dist = [[Float]](repeating: [Float](repeating: 0, count: n), count: n)
        for i in 0..<n {
            for j in (i + 1)..<n {
                var sim: Float = 0
                for d in 0..<dim { sim += normed[i][d] * normed[j][d] }
                let d = max(0, min(1.0 - sim, 2.0))
                dist[i][j] = d
                dist[j][i] = d
            }
        }

        // AHC with centroid linkage
        var clusterID = Array(0..<n)  // maps each original point to current cluster
        var centroids = normed
        var sizes = [Int](repeating: 1, count: n)
        var active = [Bool](repeating: true, count: n)

        for _ in 0..<(n - 1) {
            // Find closest pair of active clusters
            var minDist: Float = .greatestFiniteMagnitude
            var minI = -1
            var minJ = -1
            for i in 0..<centroids.count where active[i] {
                for j in (i + 1)..<centroids.count where active[j] {
                    if dist[i][j] < minDist {
                        minDist = dist[i][j]
                        minI = i
                        minJ = j
                    }
                }
            }

            guard minI >= 0, minJ >= 0 else { break }

            if minDist > threshold { break }

            // Merge: compute new centroid (weighted average, then L2-normalize)
            let sI = Float(sizes[minI])
            let sJ = Float(sizes[minJ])
            let total = sI + sJ
            var newCentroid = [Float](repeating: 0, count: dim)
            for d in 0..<dim {
                newCentroid[d] = (centroids[minI][d] * sI + centroids[minJ][d] * sJ) / total
            }
            // Re-normalize so dot product remains cosine similarity
            let newNorm = sqrt(newCentroid.reduce(0) { $0 + $1 * $1 })
            if newNorm > 1e-8 {
                for d in 0..<dim { newCentroid[d] /= newNorm }
            }

            // Deactivate merged clusters, add new
            active[minI] = false
            active[minJ] = false
            let newIdx = centroids.count
            centroids.append(newCentroid)
            sizes.append(Int(total))
            active.append(true)

            // Update distances (cosine distance to new normalized centroid)
            var newDists = [Float](repeating: 0, count: newIdx)
            for k in 0..<newIdx where active[k] {
                var sim: Float = 0
                for d in 0..<dim { sim += newCentroid[d] * centroids[k][d] }
                newDists[k] = max(0, 1.0 - sim)
            }
            // Extend dist matrix
            for row in 0..<dist.count {
                dist[row].append(newDists.indices.contains(row) ? newDists[row] : 0)
            }
            dist.append([Float](repeating: 0, count: newIdx + 1))
            for k in 0..<newIdx where active[k] {
                dist[newIdx][k] = newDists[k]
                dist[k][newIdx] = newDists[k]
            }

            // Update cluster assignments
            for i in 0..<n {
                if clusterID[i] == minI || clusterID[i] == minJ {
                    clusterID[i] = newIdx
                }
            }
        }

        // Map remaining active clusters to 0-indexed labels
        var labelMap = [Int: Int]()
        var nextLabel = 0
        var labels = [Int](repeating: 0, count: n)
        for i in 0..<n {
            let cid = clusterID[i]
            if labelMap[cid] == nil {
                labelMap[cid] = nextLabel
                nextLabel += 1
            }
            labels[i] = labelMap[cid]!
        }

        return labels
    }
}
