# Third-party model notices

Models are downloaded unchanged from the source listed for each model.
The top-level repository license and individual model licenses may differ.

## YuNet

- Source: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- File: `face_detection_yunet_2023mar.onnx`
- SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- License: MIT; see `licenses/YuNet-MIT.txt`.

## SFace

- Source: https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface
- File: `face_recognition_sface_2021dec.onnx`
- SHA-256: `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`
- License: Apache License 2.0; see `licenses/SFace-Apache-2.0.txt`.
- Upstream license: https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/LICENSE

Python dependency licenses are included with their installed distributions.

## MediaPipe Face Landmarker

- Source: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
- Versioned task: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
- SHA-256: `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`
- The bundle is downloaded unchanged; Face Landmarker model documentation lists
  Apache-2.0 licensing. MediaPipe source: https://github.com/google-ai-edge/mediapipe
- Mesh coordinates/pose are predictions from RGB, not measured physical depth.

## MiniFASNet front-frame anti-spoofing

- Upstream: https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
- ONNX exports: https://github.com/yakhyo/face-anti-spoofing/releases/tag/weights
- Licenses: https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/blob/master/LICENSE and https://github.com/yakhyo/face-anti-spoofing/blob/main/LICENSE
- `MiniFASNetV2.onnx`, 2.7× face crop, SHA-256 `b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907`
- `MiniFASNetV1SE.onnx`, 4.0× face crop, SHA-256 `ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676`
