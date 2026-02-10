// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "AxiiDiarization",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "AxiiDiarization", targets: ["AxiiDiarization"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", from: "0.21.0"),
        .package(url: "https://github.com/apple/swift-argument-parser.git", from: "1.2.0"),
        .package(url: "https://github.com/FluidInference/FluidAudio", branch: "main"),
    ],
    targets: [
        .target(
            name: "AxiiDiarization",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
            ],
            linkerSettings: [.linkedFramework("CoreML")]
        ),
        .executableTarget(
            name: "DiarCLI",
            dependencies: [
                "AxiiDiarization",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]
        ),
        .executableTarget(
            name: "DiarUI",
            dependencies: [
                "AxiiDiarization",
                .product(name: "FluidAudio", package: "FluidAudio"),
            ],
            linkerSettings: [
                .linkedFramework("AVFoundation"),
            ]
        ),
        .testTarget(
            name: "AxiiDiarizationTests",
            dependencies: ["AxiiDiarization"]
        ),
    ]
)
