Footfall Counter (YOLOv8 + DeepSORT) 

Counts people entering and exiting across a virtual line in videos and live webcam.

Features
    Detects people with YOLOv8.

    Tracks each person with DeepSORT (unique IDs).

    Counts once per crossing with direction (Entry/Exit).

Files

File Name	                            Purpose	                                    Counting Method

Footfall_counter.py	                 Video (dynamic)	    Line follows the detected door (COCO ID 63).

Real time_Footfall_counter.py	     Webcam (fixed)	        Line at a fixed pixel Y (default LINE_Y = 250).


Install

     Python 3.8+

     Install libraries:


pip install ultralytics opencv-python deep-sort-realtime numpy tqdm

Run
   Dynamic (video file):

python Footfall_counter.py

python "Real time_Footfall_counter.py"

How Counting Works :
      A horizontal virtual line (ROI) is defined.

      Each person has a unique ID and a centroid.

      When a centroid moves across the line:

         Moving down = Entry.

         Moving up = Exit.

      Each ID is counted only once per crossing.

Settings to Adjust :
      Model: yolov8n.pt (faster) or yolov8s.pt (more accurate).

      Confidence/IoU thresholds for detection.

      LINE_Y for fixed mode.

      Door-anchor offset for dynamic mode.

      DeepSORT params: max_age, n_init, distance threshold.

