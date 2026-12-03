{
    "header": {
        "releaseVersion": "2026.1.0+develop",
        "fileVersion": "2.0",
        "nodesVersions": {
            "CameraInit": "12.0",
            "CopyFiles": "1.3",
            "Marigold": "2.0"
        },
        "template": true,
        "templateInfo": {
            "category": "Image Processing",
            "icon": "image"
        }
    },
    "graph": {
        "CameraInit_1": {
            "nodeType": "CameraInit",
            "position": [
                0,
                0
            ],
            "inputs": {}
        },
        "CopyFiles_1": {
            "nodeType": "CopyFiles",
            "position": [
                400,
                0
            ],
            "inputs": {
                "inputFiles": [
                    "{Marigold_1.output}"
                ]
            }
        },
        "Marigold_1": {
            "nodeType": "Marigold",
            "position": [
                200,
                0
            ],
            "inputs": {
                "inputImages": "{CameraInit_1.output}",
                "computeNormals": false,
                "computeLighting": false,
                "computeAppearance": false
            }
        }
    }
}