import cv2
import mediapipe as mp
import time
import math

def main():
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    cap = cv2.VideoCapture(0)
    print("[INIT] Velocity Subsystem Online. Wave hand rapidly to test.")

    # --- TRACKING MEMORY (Video Analysis Layer) ---
    # Stores the last known position and timestamp for each detected hand ID
    # Format: { hand_id: ( (last_x, last_y), last_timestamp ) }
    history = {}
    SLASH_THRESHOLD = 1.8  # Tuned lower-bound speed for an intentional slash

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_id, hand_landmarks in enumerate(results.multi_hand_landmarks):
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Extract current Landmark 8 metrics
                index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                current_x = index_tip.x
                current_y = index_tip.y
                current_time = time.time()  # High-precision current timestamp

                # Calculate differential vectors if historical frame state exists
                if hand_id in history:
                    prev_pos, prev_time = history[hand_id]
                    prev_x, prev_y = prev_pos
                    
                    # Compute temporal difference (dt)
                    dt = current_time - prev_time
                    
                    if dt > 0:
                        # Step 1: Calculate structural instantaneous velocities
                        v_x = (current_x - prev_x) / dt
                        v_y = (current_y - prev_y) / dt
                        
                        # Step 2: Compute overall magnitude vector (hypotenuse)
                        velocity_magnitude = math.sqrt(v_x**2 + v_y**2)

                        # Step 3: Threshold check for classification
                        if velocity_magnitude > SLASH_THRESHOLD:
                            print(f"🔥 SLASH DETECTED! Hand [{hand_id}] Speed: {velocity_magnitude:.2f} units/sec")
                        else:
                            print(f"Idle moving... Speed: {velocity_magnitude:.2f}")

                # Save current parameters as the history point for the next incoming frame
                history[hand_id] = ((current_x, current_y), current_time)

        cv2.imshow("Saber Vision : MileStone 2 (Temporal Vectors)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()