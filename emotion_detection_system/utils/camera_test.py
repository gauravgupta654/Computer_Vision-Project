"""
Camera Testing Utility
======================

This script tests camera functionality and helps identify the correct camera index.

Author: AI Assistant
Date: 2026-03-29
"""

import cv2
import time
import sys

def test_camera(camera_index=0, width=640, height=480, duration=10):
    """
    Test a specific camera.
    
    Args:
        camera_index (int): Camera index to test
        width (int): Frame width
        height (int): Frame height
        duration (int): Test duration in seconds
    """
    print(f"Testing camera {camera_index}...")
    
    # Initialize camera
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"❌ Cannot open camera {camera_index}")
        return False
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # Get actual camera properties
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"✅ Camera {camera_index} opened successfully")
    print(f"   Resolution: {actual_width}x{actual_height}")
    print(f"   FPS: {actual_fps}")
    
    # Test frame capture
    print(f"   Testing for {duration} seconds...")
    print("   Press 'q' to quit early")
    
    start_time = time.time()
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print(f"❌ Failed to capture frame from camera {camera_index}")
            cap.release()
            return False
        
        frame_count += 1
        
        # Add camera info to frame
        info_text = f"Camera {camera_index} | {actual_width}x{actual_height} | FPS: {actual_fps:.1f}"
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow(f'Camera Test - Index {camera_index}', frame)
        
        # Check for quit or timeout
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        if time.time() - start_time > duration:
            break
    
    # Calculate actual FPS
    elapsed_time = time.time() - start_time
    actual_fps_measured = frame_count / elapsed_time
    
    print(f"✅ Camera {camera_index} test completed")
    print(f"   Captured {frame_count} frames in {elapsed_time:.2f} seconds")
    print(f"   Measured FPS: {actual_fps_measured:.2f}")
    
    cap.release()
    cv2.destroyAllWindows()
    
    return True

def scan_cameras(max_cameras=10):
    """
    Scan for available cameras.
    
    Args:
        max_cameras (int): Maximum number of cameras to check
    """
    print("Scanning for available cameras...")
    print("=" * 50)
    
    available_cameras = []
    
    for i in range(max_cameras):
        cap = cv2.VideoCapture(i)
        
        if cap.isOpened():
            # Try to read a frame
            ret, frame = cap.read()
            
            if ret:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                available_cameras.append((i, width, height))
                print(f"✅ Camera {i}: {width}x{height}")
            else:
                print(f"❌ Camera {i}: Failed to capture frame")
            
            cap.release()
        else:
            print(f"❌ Camera {i}: Not available")
    
    print("=" * 50)
    print(f"Found {len(available_cameras)} available camera(s)")
    
    return available_cameras

def main():
    """
    Main function for camera testing.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Camera testing utility')
    parser.add_argument('--scan', action='store_true',
                       help='Scan for available cameras')
    parser.add_argument('--test', type=int,
                       help='Test specific camera index')
    parser.add_argument('--max-cameras', type=int, default=10,
                       help='Maximum cameras to scan')
    parser.add_argument('--duration', type=int, default=10,
                       help='Test duration in seconds')
    parser.add_argument('--width', type=int, default=640,
                       help='Frame width')
    parser.add_argument('--height', type=int, default=480,
                       help='Frame height')
    
    args = parser.parse_args()
    
    print("Camera Testing Utility")
    print("=" * 50)
    
    if args.scan:
        # Scan for cameras
        available_cameras = scan_cameras(args.max_cameras)
        
        if available_cameras:
            print("\nWould you like to test any camera? (y/n)")
            choice = input().strip().lower()
            
            if choice == 'y':
                print("Enter camera index to test:")
                try:
                    camera_index = int(input().strip())
                    test_camera(camera_index, args.width, args.height, args.duration)
                except ValueError:
                    print("Invalid camera index")
    
    elif args.test is not None:
        # Test specific camera
        test_camera(args.test, args.width, args.height, args.duration)
    
    else:
        # Default: scan and test first available camera
        available_cameras = scan_cameras(args.max_cameras)
        
        if available_cameras:
            print(f"\nTesting first available camera (index {available_cameras[0][0]})...")
            test_camera(available_cameras[0][0], args.width, args.height, args.duration)
        else:
            print("No cameras found!")
            print("\nTroubleshooting:")
            print("1. Make sure your camera is connected")
            print("2. Check if other applications are using the camera")
            print("3. Try running with administrator privileges")
            print("4. Update camera drivers")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nCamera test interrupted by user")
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"\nError: {e}")
        cv2.destroyAllWindows()
