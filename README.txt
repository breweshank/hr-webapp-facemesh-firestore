hr-webapp-facemesh-firestore
============================

This project is a client-side heart-rate estimator using the webcam + MediaPipe FaceMesh for ROI tracking.
It saves reasonable measurements to Firestore (replace the Firebase config before deploying).

How to use
----------
1. Open `public/app.js` and replace FIREBASE_CONFIG with your Firebase project's config object.
   - Find this config in Firebase Console -> Project settings -> SDK setup and configuration -> Web SDK.

2. Deploy steps (VS Code terminal):
   npm install -g firebase-tools
   firebase login
   firebase init hosting   (choose existing project, set public to "public", do NOT overwrite index.html)
   firebase deploy

Local testing
-------------
Run a local static server (to allow webcam permissions):
python -m http.server 8000
Open http://localhost:8000/public/

Firestore
---------
Measurements are saved to collection `measurements` with fields: { bpm, quality, timestamp }.
Make sure your Firestore rules allow writes, or configure authenticated rules as needed.
