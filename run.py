import sys
import os
import argparse
import threading
import json
import uvicorn
import logging
from src.config import CONFIG
from src.database import DatabaseManager
from src.pipeline import PipelineOrchestrator
from src.logger import setup_logging

logger = logging.getLogger(__name__)


class _GracefulUvicornServer(uvicorn.Server):
    """Uvicorn server subclass that wakes open SSE/MJPEG streams on the event loop before shutdown waits."""

    async def shutdown(self, sockets=None):
        try:
            from src.api import signal_stream_shutdown
            signal_stream_shutdown()
        except Exception:
            pass
        await super().shutdown(sockets=sockets)

def run_pipeline(orchestrator, rtsp_url):
    """
    Helper target function to run the continuous stream pipeline inside a background thread.

    Args:
        orchestrator: PipelineOrchestrator instance.
        rtsp_url: Target camera stream URL.
    """
    logger.info(f"Starting CCTV Monitoring Pipeline thread on: {rtsp_url}")
    try:
        orchestrator.run_on_stream(rtsp_url)
    except KeyboardInterrupt:
        logger.info("Stopping pipeline thread due to KeyboardInterrupt...")

def main():
    """
    Daemon entry point. Parses command-line arguments to override defaults,
    initializes the SQLite database, and runs the uvicorn FastAPI server and/or
    the background stream processing pipeline thread.
    """
    # Setup central logging first
    setup_logging(
        log_level=CONFIG.log_level,
        log_file=CONFIG.log_file,
        max_bytes=CONFIG.log_max_bytes,
        backup_count=CONFIG.log_backup_count
    )
    logger.info("CCTV Monitoring Daemon starting...")

    parser = argparse.ArgumentParser(description="House Presence Monitoring System Daemon")
    parser.add_argument("--rtsp", type=str, default=CONFIG.rtsp_url, help="RTSP stream URL")
    parser.add_argument("--tripwire", type=str, default=None, 
                        help="Coordinates of the tripwire as a comma-separated list of four floats (x1,y1,x2,y2) or JSON string")
    parser.add_argument("--roi", type=str, default=None,
                        help="Coordinates of the motion detection ROI as a comma-separated list of four floats (x1,y1,x2,y2) or JSON string")
    parser.add_argument("--model", type=str, default=CONFIG.model_name,
                        help="YOLO model configuration name or local PT path")
    parser.add_argument("--host", type=str, default=CONFIG.host, help="FastAPI host")
    parser.add_argument("--port", type=int, default=CONFIG.port, help="FastAPI port")
    parser.add_argument("--no-api", action="store_true", help="Disable the FastAPI server")
    parser.add_argument("--no-pipeline", action="store_true", help="Disable the stream monitoring pipeline")
    
    args = parser.parse_args()
    
    # Override tripwire line if provided via CLI
    tripwire_line = CONFIG.tripwire_line
    if args.tripwire:
        try:
            # Try to parse as JSON
            parsed = json.loads(args.tripwire)
            if isinstance(parsed, list) and len(parsed) == 2:
                tripwire_line = [(float(p[0]), float(p[1])) for p in parsed]
                logger.info(f"Overriding tripwire line from CLI: {tripwire_line}")
        except Exception:
            try:
                # Fallback to comma-separated floats
                floats = [float(x.strip()) for x in args.tripwire.split(",") if x.strip()]
                if len(floats) == 4:
                    tripwire_line = [(floats[0], floats[1]), (floats[2], floats[3])]
                    logger.info(f"Overriding tripwire line from CLI list: {tripwire_line}")
                else:
                    logger.error("Error: Tripwire CLI format must be x1,y1,x2,y2")
                    sys.exit(1)
            except Exception as e:
                logger.error(f"Error parsing tripwire parameter: {e}")
                sys.exit(1)
                
    # Override motion ROI if provided via CLI
    motion_roi = CONFIG.motion_roi
    if args.roi:
        try:
            # Try to parse as JSON
            parsed = json.loads(args.roi)
            if isinstance(parsed, list):
                motion_roi = [(float(p[0]), float(p[1])) for p in parsed]
                logger.info(f"Overriding motion ROI from CLI: {motion_roi}")
        except Exception:
            try:
                # Fallback to comma-separated floats
                floats = [float(x.strip()) for x in args.roi.split(",") if x.strip()]
                if len(floats) >= 4 and len(floats) % 2 == 0:
                    motion_roi = [(floats[i], floats[i+1]) for i in range(0, len(floats), 2)]
                    logger.info(f"Overriding motion ROI from CLI list: {motion_roi}")
                else:
                    logger.error("Error: Motion ROI CLI format must contain even number of coordinates (x1,y1,x2,y2,...)")
                    sys.exit(1)
            except Exception as e:
                logger.error(f"Error parsing motion ROI parameter: {e}")
                sys.exit(1)

    # Initialize DB
    logger.info(f"Initializing presence database at: {CONFIG.db_path}")
    db_manager = DatabaseManager(CONFIG.db_path, clip_dir=CONFIG.diagnostic_clip_dir)
    
    threads = []
    orchestrator = None
    
    if not args.no_pipeline:
        # Pass custom overrides via from_config factories so all CONFIG fields propagate
        from src.object_tracker import ObjectTracker
        tracker = ObjectTracker.from_config(
            CONFIG,
            model_name=args.model,
            tripwire_line=tripwire_line
        )
        from src.motion_detector import MotionDetector
        detector = MotionDetector.from_config(
            CONFIG,
            roi=motion_roi
        )
        orchestrator = PipelineOrchestrator(
            db_manager=db_manager, 
            motion_detector=detector,
            object_tracker=tracker,
            fps_limit=CONFIG.fps_limit,
            cooldown_frames=CONFIG.motion_cooldown_frames
        )
        
        pipeline_thread = threading.Thread(
            target=run_pipeline, 
            args=(orchestrator, args.rtsp), 
            daemon=True
        )
        pipeline_thread.start()
        threads.append(pipeline_thread)
        
    if not args.no_api:
        logger.info(f"Starting Query API on http://{args.host}:{args.port}")
        try:
            config = uvicorn.Config(
                "src.api:app",
                host=args.host,
                port=args.port,
                log_level="info",
                timeout_graceful_shutdown=3,
            )
            server = _GracefulUvicornServer(config)
            server.run()
        except KeyboardInterrupt:
            logger.info("Stopping API server due to KeyboardInterrupt...")
        finally:
            if orchestrator:
                orchestrator.stop()
    else:
        if threads:
            try:
                for t in threads:
                    t.join()
            except KeyboardInterrupt:
                logger.info("Exiting...")
                if orchestrator:
                    orchestrator.stop()

if __name__ == "__main__":
    main()
