// swift-tools-version: 6.0
// Dev tools for AxiiDiarization (CLI + UI).
// Build: cd Tools && swift build -c release
// Run:   cd Tools && swift run DiarCLI -- <args>

import PackageDescription

let package = Package(
    name: "DiarTools",
    platforms: [.macOS(.v14)],
    dependencies: [
        .package(path: ".."),
        .package(url: "https://github.com/apple/swift-argument-parser.git", from: "1.2.0"),
        .package(url: "https://github.com/FluidInference/FluidAudio", branch: "main"),
    ],
    targets: [
        .executableTarget(
            name: "DiarCLI",
            dependencies: [
                .product(name: "AxiiDiarization", package: "AxiiDiarization"),
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]
        ),
        .executableTarget(
            name: "DiarUI",
            dependencies: [
                .product(name: "AxiiDiarization", package: "AxiiDiarization"),
                .product(name: "FluidAudio", package: "FluidAudio"),
            ],
            linkerSettings: [
                .linkedFramework("AVFoundation"),
            ]
        ),
    ]
)
