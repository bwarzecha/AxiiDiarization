// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "AxiiDiarization",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "AxiiDiarization", targets: ["AxiiDiarization"]),
    ],
    dependencies: [],
    targets: [
        .target(
            name: "AxiiDiarization",
            dependencies: [],
            linkerSettings: [
                .linkedFramework("CoreML"),
                .linkedFramework("Accelerate"),
            ]
        ),
        .testTarget(
            name: "AxiiDiarizationTests",
            dependencies: ["AxiiDiarization"]
        ),
    ]
)
