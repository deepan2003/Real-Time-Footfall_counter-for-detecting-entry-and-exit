
import cv2
import numpy as np
import sys
from ultralytics import YOLO 
from tqdm import tqdm 

# --- DeepSORT Imports ---
try:
    from deep_sort_realtime.deepsort_tracker import DeepSort 
except ImportError:
    print("CRITICAL ERROR: 'deep-sort-realtime' not configured. Run: !pip install deep-sort-realtime")
    sys.exit(1)



# --- VIDEO PATHS (MODIFIED BACK TO FILE) ---
VIDEO_SOURCE = r'D:\downloaded_video_assign.mp4' # Input video file path
OUTPUT_PATH = r'D:\processed_door_footfall_output9.avi' # Output video file path

# --- DYNAMIC ANCHOR SETUP ---
PEOPLE_CLASS_ID = 0    # COCO Class ID for 'person'
ANCHOR_OBJECT_ID = 63  # COCO Class ID for 'door'
ANCHOR_LINE_OFFSET = 5 


ENTRY_DIRECTION = 1    
EXIT_DIRECTION = -1    


LINE_Y = 0             
LINE_COLOR = (0, 255, 255) 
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
    global ENTRY_COUNT, EXIT_COUNT, track_history, LINE_Y
    
    # 1. Initialize Models and Video
    yolo_model = YOLO('yolov8n.pt') 
    deepsort_tracker = DeepSort(max_age=30, n_init=3) 
    
    cap = cv2.VideoCapture(VIDEO_SOURCE)


    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) 

    
    prev_anchor_y = frame_height - 100 
    
    # Initialize Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (frame_width, frame_height))

    print(f"\nProcessing video: {VIDEO_SOURCE}")
    print(f"Tracking Anchor: Door (ID {ANCHOR_OBJECT_ID}). Output to: {OUTPUT_PATH}")
    

    for _ in tqdm(range(total_frames), desc="Tracking Footfall"):
        ret, frame = cap.read()
        if not ret:
            print("INFO: Video stream ended.")
            break

        # --- STEP A: DETECTION (YOLO) ---
        results = yolo_model(frame, verbose=False)
        detections_list = []
        anchor_bboxes = []
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()
            conf_scores = results[0].boxes.conf.cpu().numpy()
            
            for box, cls, conf in zip(boxes_xyxy, classes, conf_scores):
                if conf > 0.5:
                    bbox_xywh = xyxy_to_xywh(box)
                    
                    if int(cls) == PEOPLE_CLASS_ID:
                        detections_list.append((bbox_xywh, conf, 'person'))
                    
                    elif int(cls) == ANCHOR_OBJECT_ID:
                        anchor_bboxes.append(box)

        # --- DYNAMIC LINE ADJUSTMENT (Door Anchor) ---
        if anchor_bboxes:
            door_bottom_y = int(anchor_bboxes[0][3])
            current_anchor_y = door_bottom_y - ANCHOR_LINE_OFFSET
            LINE_Y = int(0.7 * current_anchor_y + 0.3 * prev_anchor_y) 
            prev_anchor_y = LINE_Y
            
        else:
            LINE_Y = int(prev_anchor_y)

        # Update the dynamic line coordinates
        LINE_START = (0, LINE_Y)
        LINE_END = (frame_width, LINE_Y)

        # --- STEP B: TRACKING (DeepSORT) ---
        tracked_results = deepsort_tracker.update_tracks(detections_list, frame=frame)
            
        # --- STEP C: COUNTING LOGIC (Single Count Verified) ---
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
        cv2.line(frame, LINE_START, LINE_END, LINE_COLOR, 3) 
        cv2.putText(frame, f"Dynamic Line Y: {LINE_Y}", (frame_width - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, LINE_COLOR, 2, cv2.LINE_AA)
        cv2.putText(frame, f"ENTRIES: {ENTRY_COUNT}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"EXITS: {EXIT_COUNT}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        out.write(frame)
        
        # Display window for progress monitoring (optional, can be commented out)
        cv2.imshow('Footfall Counter (Dynamic Door Anchor)', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 7. Final Output and Cleanup
    cap.release()
    out.release() 
    cv2.destroyAllWindows()
    
    print("\n--- Final Counts ---") 
    print(f"Video processing complete. Output saved to: {OUTPUT_PATH}")
    print(f"Total People Entered: {ENTRY_COUNT}")
    print(f"Total People Exited: {EXIT_COUNT}")

if __name__ == '__main__':
    footfall_counter_main()