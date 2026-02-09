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
        let normed = embeddings.map { vec -> [Float] in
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

        // AHC with centroid linkage using Lance-Williams distance updates
        // (matches scipy.cluster.hierarchy.linkage(method="centroid"))
        var clusterID = Array(0..<n)  // maps each original point to current cluster
        var sizes = [Int](repeating: 1, count: n)
        var active = [Bool](repeating: true, count: n)
        var totalNodes = n

        for _ in 0..<(n - 1) {
            // Find closest pair of active clusters
            var minDist: Float = .greatestFiniteMagnitude
            var minI = -1
            var minJ = -1
            for i in 0..<totalNodes where active[i] {
                for j in (i + 1)..<totalNodes where active[j] {
                    if dist[i][j] < minDist {
                        minDist = dist[i][j]
                        minI = i
                        minJ = j
                    }
                }
            }

            guard minI >= 0, minJ >= 0 else { break }

            if minDist > threshold { break }

            // Lance-Williams formula for centroid linkage:
            // d(ij,k)^2 = alpha_i * d(i,k)^2 + alpha_j * d(j,k)^2 + beta * d(i,j)^2
            let nI = Float(sizes[minI])
            let nJ = Float(sizes[minJ])
            let nTotal = nI + nJ
            let alphaI = nI / nTotal
            let alphaJ = nJ / nTotal
            let beta = -(nI * nJ) / (nTotal * nTotal)
            let dIJ_sq = minDist * minDist

            // Compute new distances via Lance-Williams
            var newDists = [Float](repeating: 0, count: totalNodes)
            for k in 0..<totalNodes where active[k] {
                let dIK = dist[minI][k]
                let dJK = dist[minJ][k]
                let d_sq = alphaI * dIK * dIK + alphaJ * dJK * dJK + beta * dIJ_sq
                newDists[k] = sqrt(max(0, d_sq))
            }

            // Deactivate merged clusters, add new
            active[minI] = false
            active[minJ] = false
            let newIdx = totalNodes
            totalNodes += 1
            sizes.append(Int(nTotal))
            active.append(true)

            // Extend dist matrix with Lance-Williams distances
            for row in 0..<dist.count {
                dist[row].append(row < newDists.count ? newDists[row] : 0)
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
