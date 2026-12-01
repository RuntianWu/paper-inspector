// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "PaperInspector",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "PaperInspector", targets: ["PaperInspector"]),
        // the engine's reader for text printed inside images (macOS Vision); build_app.sh puts it in the app
        .executable(name: "pi-textfind", targets: ["TextFind"]),
    ],
    targets: [
        .executableTarget(name: "PaperInspector", path: "Sources/PaperInspector"),
        .executableTarget(name: "TextFind", path: "Sources/TextFind"),
        .testTarget(name: "PaperInspectorTests", dependencies: ["PaperInspector"], path: "Tests/PaperInspectorTests"),
    ],
    swiftLanguageVersions: [.v5]
)
