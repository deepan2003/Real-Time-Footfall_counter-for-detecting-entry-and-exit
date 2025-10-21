
import cv2
import numpy as np
import sys
from ultralytics import YOLO 


# --- DeepSORT Imports ---
try:
   
    from deep_sort_realtime.deepsort_tracker import DeepSort 
except ImportError:
    print("CRITICAL ERROR: 'deep-sort-realtime' not configured. Run: !pip install deep-sort-realtime")
    sys.exit(1)


# --- CAMERA/VIDEO PATHS MODIFIED FOR REAL-TIME ---
VIDEO_SOURCE = 0 
OUTPUT_PATH = 'realtime_fixed_footfall_output.avi' # Saved output file

LINE_Y = 250 


ENTRY_DIRECTION = 1 
EXIT_DIRECTION = -1   

# --- GLOBAL VARIABLES ---
LINE_START = (0, LINE_Y) 
LINE_END = (1280, LINE_Y) 

ENTRY_COUNT = 0
EXIT_COUNT = 0
track_history = {} 


def get_centroid(bbox):
    """Calculates the center point (centroid) of a bounding box: [x1, y1, x2, y2]."""
    x_center = int((bbox[0] + bbox[2]) / 2)
    y_center = int((bbox[1] + bbox[3]) / 2)
    return (x_center, y_center)

def xyxy_to_xywh(bbox_xyxy):
    """ Converts [x1, y1, x2, y2] to [x, y, w, h] format required by the tracker. """
    x_min, y_min, x_max, y_max = bbox_xyxy
    w = x_max - x_min
    h = y_max - y_min
    return [x_min, y_min, w, h]


def footfall_counter_main():
    global ENTRY_COUNT, EXIT_COUNT, track_history, LINE_END, LINE_Y
    
    # 1. Initialize Models and Video
    yolo_model = YOLO('yolov8n.pt') 
    deepsort_tracker = DeepSort(max_age=30, n_init=3) 
    
    cap = cv2.VideoCapture(VIDEO_SOURCE)

    if not cap.isOpened():
        print(f"Error: Cannot open camera with index {VIDEO_SOURCE}. Check connections or permissions.")
        sys.exit(1)

    # Get camera properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)


    LINE_END = (frame_width, LINE_Y) 
    
    # Initialize Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (frame_width, frame_height))

    print(f"\nSTARTING REAL-TIME CAMERA FEED (Fixed Line).")
    print(f"Counting Line is FIXED at Y-coordinate: {LINE_Y}")
    
   
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("INFO: Stream ended or frame lost.")
            break

        # --- STEP A: DETECTION (YOLO) ---
        results = yolo_model(frame, verbose=False)
        detections_list = []
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()
            conf_scores = results[0].boxes.conf.cpu().numpy()
            
            for box, cls, conf in zip(boxes_xyxy, classes, conf_scores):
                if int(cls) == 0 and conf > 0.5: # Only track 'person' (ID 0)
                    bbox_xywh = xyxy_to_xywh(box)
                    detections_list.append((bbox_xywh, conf, 'person'))


        # --- STEP B: TRACKING (DeepSORT) ---
        tracked_results = deepsort_tracker.update_tracks(detections_list, frame=frame)
            
 
        current_ids = set()
        
        for track in tracked_results:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            current_ids.add(track_id)
            
            bbox = track.to_ltrb() 
            x_center, y_center = get_centroid(bbox)

            # Draw BBOX and ID 
            bbox_int = [int(b) for b in bbox] 
            cv2.rectangle(frame, (bbox_int[0], bbox_int[1]), (bbox_int[2], bbox_int[3]), (0, 255, 0), 2)
            cv2.putText(frame, f"ID: {track_id}", (bbox_int[0], bbox_int[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        
            if track_id not in track_history:
               
                track_history[track_id] = y_center
                continue

            prev_y = track_history[track_id]
            
          
            if prev_y > LINE_Y and y_center <= LINE_Y:
              
                if EXIT_DIRECTION == -1: 
                    EXIT_COUNT += 1
                elif ENTRY_DIRECTION == -1:
                    ENTRY_COUNT += 1
            
      
            elif prev_y < LINE_Y and y_center >= LINE_Y:
            
                if ENTRY_DIRECTION == 1:
                    ENTRY_COUNT += 1
                elif EXIT_DIRECTION == 1:
                    EXIT_COUNT += 1

           
            track_history[track_id] = y_center

        # 6. Cleanup history
        keys_to_delete = [id for id in track_history if id not in current_ids]
        for id in keys_to_delete:
            del track_history[id]

        # --- STEP D: VISUALIZATION and VIDEO WRITING ---
        
       
        cv2.line(frame, (0, LINE_Y), (frame_width, LINE_Y), (0, 0, 255), 3) 
        
        
        cv2.putText(frame, f"EXITS: {ENTRY_COUNT}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"ENTRIES: {EXIT_COUNT}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        out.write(frame)
        cv2.imshow('Footfall Counter (Real-Time)', frame)
        
        # Press 'q' to quit the live feed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 7. Final Output and Cleanup
    cap.release()
    out.release() 
    cv2.destroyAllWindows()
    
    print("\n--- Final Counts ---") 
    print(f"Real-time processing stopped. Output saved to: {OUTPUT_PATH}")
    print(f"Total People Entered: {ENTRY_COUNT}")
    print(f"Total People Exited: {EXIT_COUNT}")

if __name__ == '__main__':
    footfall_counter_main()