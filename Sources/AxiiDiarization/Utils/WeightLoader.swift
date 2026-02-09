// Safetensors weight loading utility.

import MLX
import MLXNN
import Foundation

public enum WeightLoader {
    /// Load safetensors weights and apply to a module.
    /// - Parameters:
    ///   - url: Path to .safetensors file
    ///   - module: The MLXNN Module to load weights into
    public static func load(from url: URL, into module: Module) throws {
        let weights = try MLX.loadArrays(url: url)
        let pairs = weights.map { ($0.key, $0.value) }
        module.update(parameters: ModuleParameters.unflattened(pairs))
    }

    /// Load safetensors weights from a file path string.
    public static func load(path: String, into module: Module) throws {
        let url = URL(fileURLWithPath: path)
        try load(from: url, into: module)
    }
}
