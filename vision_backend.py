import cv2
import mediapipe as mp
import asyncio
import websockets
import json
import time
import math

class PerceptionServer:
    def __init__(self):
        """
        USE CASE: Core Subsystem Initialization
        - Boots up the Google MediaPipe Neural Network hand tracking models.
        - Sets up the localized frame-to-frame historical tracking data structures.
        """
        # Initialize the legacy structural components of MediaPipe
        self.mp_hands = mp.solutions.hands
        
        # Configure the neural network backend parameter settings
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,       # False forces tracking optimization across continuous time-series video frames
            max_num_hands=2,               # Allocates memory buffers to track up to two individual player hands (sabers)
            min_detection_confidence=0.7,  # Lower bound threshold for initial hand structural localization
            min_tracking_confidence=0.7    # Multi-frame joint permanence continuation verification threshold
        )

        # Video Analysis Memory Map: Keeps track of coordinates across successive frame intervals
        # Schema -> { hand_id : ((last_x, last_y), last_timestamp) }
        self.history = {}
        
        # Instantaneous physical velocity vector cutoff magnitude for classifying an intentional "Slash" action
        self.slash_threshold = 1.8 

    def process_spatial_calculus(self, hand_id, curr_x, curr_y, curr_time):
        """
        USE CASE: Temporal Velocity Vector Calculus (Video Analysis)
        - Calculates the coordinate derivative differentials divided by the exact time delta (dt).
        - Standardizes output velocities to stay uniform regardless of hardware frame rate drops.
        
        MTECH COMPONENT ANALYSIS: 
        1. Checks if historical frame memory state exists for the active tracking index[cite: 1156].
        2. Evaluates positional differences relative to the precise elapsed system timestamp delta (dt)[cite: 1100, 1154].
        3. Combines dimensional vectors (v_x, v_y) into an absolute magnitude via the Pythagorean theorem.
        4. Classifies the movement state as a passive hover or an active slashing strike.
        """
        # If this is the very first frame identifying this hand index, cache the baseline state and return zeroes
        if hand_id not in self.history:
            self.history[hand_id] = ((curr_x, curr_y), curr_time)
            return 0.0, 0.0, False
            
        # Extract the historical parameters from the previous frame's temporal lookup table
        prev_pos, prev_time = self.history[hand_id]
        prev_x, prev_y = prev_pos

        # Calculate absolute elapsed time delta (dt) down to millisecond precision [cite: 1154]
        dt = curr_time - prev_time
        
        # Safeguard condition: Avoid division-by-zero errors if processing concurrency overlaps frames
        if dt <= 0:
            return 0.0, 0.0, False
        
        # Calculate directional physical velocities invariant to frame jitter [cite: 1043, 1100]
        v_x = (curr_x - prev_x) / dt
        v_y = (curr_y - prev_y) / dt
        
        # Apply the Pythagorean theorem to find the structural velocity vector magnitude
        velocity_magnitude = math.sqrt(v_x ** 2 + v_y ** 2)

        # Overwrite temporal history markers with current properties to initialize the next frame's loop baseline
        self.history[hand_id] = ((curr_x, curr_y), curr_time)

        # Binary threshold evaluation classification to establish the player's intentional movement state
        is_slashing = velocity_magnitude > self.slash_threshold
        
        return v_x, v_y, bool(is_slashing)
    
    async def client_handler(self, websocket):
        """
        USE CASE: Asynchronous Persistent Telemetry Pipeline (I/O Bound worker)
        - Directly handles live webcam sensor frame capture and color space conversions.
        - Packs real-time physical features into lightweight JSON arrays and broadcasts them to Unity[cite: 1475].
        
        CONCURRENCY IMPLEMENTATION:
        - Runs inside a non-blocking asynchronous event worker using the `asyncio` engine[cite: 1173, 1174].
        - Iterates through camera captures, triggers machine learning pipeline evaluations, and streams 
          network frames without blocking data flow or causing execution freezing[cite: 1174].
        """
        print(f"[NET_CONNECTED] Game engine client attached via: {websocket.remote_address}")
        
        # Mount the hardware video capture module (0 represents the default integrated camera interface)
        cap = cv2.VideoCapture(0)

        try: 
            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    # Concurrency yield optimization: If a frame drops, yield loop execution to clear socket queues [cite: 1174]
                    await asyncio.sleep(0.001) 
                    continue
                
                # Flip camera frame horizontally to generate a mirror view for intuitive human coordinate mapping
                frame = cv2.flip(frame, 1)
                
                # MediaPipe processes RGB tensors; OpenCV reads frames in standard BGR formats by default
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Execute neural network inference maps directly across the frame data matrix
                results = self.hands.process(rgb_frame)

                # Initialize empty payload list to bundle multi-hand features for this specific frame context
                telemetry_payload = []

                # Verify if any hand extremities were localized within the visual sensor bounds
                if results.multi_hand_landmarks:
                    for hand_id, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        
                        # Isolate landmark index 8 representing the absolute geometric tip of the index finger
                        tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
                        t_now = time.time()

                        # Pass tracking variables down into the temporal calculus engine
                        vx, vy, slash_state = self.process_spatial_calculus(hand_id, tip.x, tip.y, t_now)

                        # Package calculated physics metrics into standard structured dictionary formats
                        # NOTE: "slash" matches the exact key expected by the Unity C# JSON deserialization matrix
                        telemetry_payload.append({
                            "id": hand_id,
                            "x": float(tip.x),
                            "y": float(tip.y),
                            "vx": float(vx),
                            "vy": float(vy),
                            "slash": slash_state
                        })

                # Optimization Gate: Ensure full multi-hand frame status is streamed together as a single array packet
                if telemetry_payload:
                    # Serialize the Python features dictionary array payload into a clean JSON text string [cite: 1178]
                    json_string = json.dumps(telemetry_payload)
                    
                    # Push JSON telemetry packets instantly across the local network WebSocket stack [cite: 1178]
                    await websocket.send(json_string)

                # Task Scheduler Handshake: Voluntarily yield thread control to prevent network blocking [cite: 1174]
                await asyncio.sleep(0.005)
                
        except websockets.exceptions.ConnectionClosed: 
            print("[NET DISCONNECTED] Game engine client dropped connection cleanly.")
        finally:
            # Safely release hardware capture resources when connection severs to prevent device lock errors
            cap.release()

    async def start_engine_async(self):
        """
        USE CASE: Asynchronous Daemon Bootstrapper
        - Initializes the WebSocket server safely within an active, running event loop context[cite: 1223].
        - Binds the network lifecycle handler to the assigned target port.
        """
        print("[LAUNCH] Initializing Local WebSocket Server on ws://localhost:8765...")
        
        # Serves the client connection handler locally using a robust modern context manager loop
        async with websockets.serve(self.client_handler, "localhost", 8765):
            # Maintains the operational life of the background process infinitely without locking out concurrent schedules
            await asyncio.Future()

    def start_engine(self): 
        """
        USE CASE: Synchronous Entry Point Gateway
        - Employs modern asyncio runtime blocks to bootstrap the server context loop cleanly[cite: 1223].
        - Prevents runtime errors regarding uninitialized event execution pools[cite: 1216].
        """
        try:
            # Safely maps the complete lifecycle wrapper within a structured background runtime daemon
            asyncio.run(self.start_engine_async())
        except KeyboardInterrupt:
            print("\n[SHUTDOWN] Perception Server terminated cleanly by user.")


if __name__ == "__main__":
    # Standard instantiation guard gate pattern execution loop
    perception_system = PerceptionServer()
    perception_system.start_engine()