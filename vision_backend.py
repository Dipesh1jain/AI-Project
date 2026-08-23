import cv2
import mediapipe as mp
import asyncio
import websockets
import json
import time
import math

class FingerGunPerceptionServer:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4
        )
        self.thumb_was_up = True
        self.last_fire_time = 0.0
        self.fire_cooldown = 0.25

    def detect_finger_gun(self, landmarks, frame_shape):
        h, w, _ = frame_shape
        
        thumb_tip = landmarks[self.mp_hands.HandLandmark.THUMB_TIP]
        index_mcp = landmarks[self.mp_hands.HandLandmark.INDEX_FINGER_MCP]
        index_tip = landmarks[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
        pinky_tip = landmarks[self.mp_hands.HandLandmark.PINKY_TIP]
        wrist = landmarks[self.mp_hands.HandLandmark.WRIST]

        # 1. Gun pose check
        dist_index = math.dist((index_tip.x, index_tip.y), (wrist.x, wrist.y))
        dist_pinky = math.dist((pinky_tip.x, pinky_tip.y), (wrist.x, wrist.y))
        is_gun = dist_index > (dist_pinky * 1.1)

        # 2. Trigger check (Normalized Euclidean distance)
        thumb_to_index_dist = math.dist((thumb_tip.x, thumb_tip.y), (index_mcp.x, index_mcp.y))
        
        trigger_pulled = False
        t_now = time.time()

        # Relaxed threshold: < 0.16 triggers a shot
        if thumb_to_index_dist < 0.16 and self.thumb_was_up:
            if t_now - self.last_fire_time > self.fire_cooldown:
                trigger_pulled = True
                self.last_fire_time = t_now
                self.thumb_was_up = False
        elif thumb_to_index_dist >= 0.18:
            self.thumb_was_up = True

        return is_gun, trigger_pulled, (index_tip.x, index_tip.y), (int(index_tip.x * w), int(index_tip.y * h))

    async def client_handler(self, websocket):
        print(f"[NET CONNECTED] Client: {websocket.remote_address}")
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 60)

        try:
            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    await asyncio.sleep(0.001)
                    continue

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(rgb_frame)

                telemetry_payload = []

                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    is_gun, fire_event, aim_pos, aim_pixel = self.detect_finger_gun(hand_landmarks.landmark, frame.shape)

                    # Draw aiming point on the camera preview
                    cv2.circle(frame, aim_pixel, 8, (0, 255, 0), -1)
                    if fire_event:
                        cv2.circle(frame, aim_pixel, 25, (0, 0, 255), 4)
                        cv2.putText(frame, "BANG!", (aim_pixel[0] - 30, aim_pixel[1] - 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                    telemetry_payload.append({
                        "aimX": float(aim_pos[0]),
                        "aimY": float(aim_pos[1]),
                        "isGun": bool(is_gun),
                        "fire": bool(fire_event)
                    })

                if telemetry_payload:
                    packet = {"items": telemetry_payload}
                    await websocket.send(json.dumps(packet))

                cv2.imshow("Finger Gun Vision", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

                await asyncio.sleep(0.005)

        except websockets.exceptions.ConnectionClosed:
            print("[NET DISCONNECTED] Client dropped connection.")
        finally:
            cap.release()
            cv2.destroyAllWindows()

    async def start_engine_async(self):
        print("[LAUNCH] Finger Gun Server on ws://localhost:8765...")
        async with websockets.serve(self.client_handler, "localhost", 8765):
            await asyncio.Future()

    def start_engine(self):
        try:
            asyncio.run(self.start_engine_async())
        except KeyboardInterrupt:
            print("\n[SHUTDOWN] Server stopped.")

if __name__ == "__main__":
    server = FingerGunPerceptionServer()
    server.start_engine()