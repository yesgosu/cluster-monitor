#!/usr/bin/env python3
"""
클러스터 화면 전원 테스트 모니터링 프로그램
정상: 15초 OFF → 15초 ON 반복
실패: 타이밍 이탈 또는 패턴 불일치 시 로그 기록
"""

import cv2
import numpy as np
import time
from datetime import datetime
import json
import sys
import os

class ClusterMonitor:
    def __init__(self, camera_index=0, tolerance=3.0):
        """
        Args:
            camera_index: 로지텍 웹캠 인덱스 (보통 0)
            tolerance: 타이밍 허용 오차 (초) - 기본 3초
        """
        # 세션 폴더 생성
        self.session_folder = f"cluster_monitor_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(self.session_folder, exist_ok=True)
        print(f"📁 세션 폴더 생성: {self.session_folder}\n")
        
        # 카메라 연결 시도 (DSHOW 실패 시 기본 백엔드로 fallback)
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        
        if not self.cap.isOpened():
            print("DirectShow 백엔드 실패, 기본 백엔드로 재시도...")
            self.cap = cv2.VideoCapture(camera_index)
        
        # 버퍼 설정으로 실시간 프레임 업데이트
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        self.tolerance = tolerance
        self.expected_on_duration = 15.0
        self.expected_off_duration = 15.0
        
        # ROI 설정 (화면 영역만 감지)
        self.roi_x1, self.roi_y1 = 0, 0
        self.roi_x2, self.roi_y2 = 0, 0
        self.roi_set = False
        
        # 상태 추적
        self.current_state = None
        self.state_start_time = None
        self.cycle_count = 0
        
        # 상태 안정화를 위한 버퍼
        self.brightness_buffer = []
        self.buffer_size = 10  # 최근 10프레임 평균
        
        # 로그 관리 - 파일 분할
        self.log_sequence = 1
        self.logs = []
        self.max_logs_per_file = 1000  # 1000개마다 새 파일
        self.current_log_file = os.path.join(self.session_folder, f"log_{self.log_sequence:03d}.json")
        
        # 녹화 관리 - 파일 분할
        self.video_writer = None
        self.recording = False
        self.video_sequence = 0
        self.current_video_file = None
        self.recording_start_time = None
        self.video_split_start_time = None
        self.max_video_duration = 3600  # 1시간 (초)
        
        # 화면 밝기 임계값 (실제 환경에 맞게 자동 조정)
        self.brightness_threshold = None
        self.calibration_done = False
        
        if not self.cap.isOpened():
            raise Exception("로지텍 웹캠을 열 수 없습니다. 연결을 확인하세요.")
        
        # 카메라 설정
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        # 카메라 워밍업 (몇 프레임 읽어서 버림)
        print("카메라 초기화 중...")
        for i in range(5):  # 5프레임만 읽기
            ret, frame = self.cap.read()
            if ret:
                print(f"  프레임 {i+1}/5 읽기 성공")
        print("카메라 준비 완료!")
        
    def set_roi(self, frame):
        """ROI(관심영역) 설정 - 마우스로 화면 영역 선택"""
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                self.roi_x1, self.roi_y1 = x, y
            elif event == cv2.EVENT_LBUTTONUP:
                self.roi_x2, self.roi_y2 = x, y
                self.roi_set = True
        
        print("\n=== ROI 설정 ===")
        print("마우스로 클러스터 화면 영역을 드래그하여 선택하세요.")
        print("선택 후 'Enter' 키를 누르세요.")
        
        clone = frame.copy()
        cv2.namedWindow("ROI 설정")
        cv2.setMouseCallback("ROI 설정", mouse_callback)
        
        while True:
            # 최신 프레임 읽기
            ret, frame = self.cap.read()
            if not ret:
                continue
                
            display = frame.copy()
            if self.roi_set:
                cv2.rectangle(display, (self.roi_x1, self.roi_y1), 
                            (self.roi_x2, self.roi_y2), (0, 255, 0), 2)
            
            cv2.imshow("ROI 설정", display)
            key = cv2.waitKey(1) & 0xFF
            
            if key == 13 and self.roi_set:  # Enter 키
                break
            elif key == 27:  # ESC 키
                cv2.destroyAllWindows()
                sys.exit()
        
        cv2.destroyAllWindows()
        print(f"ROI 설정 완료: ({self.roi_x1}, {self.roi_y1}) → ({self.roi_x2}, {self.roi_y2})")
    
    def calibrate_threshold(self):
        """화면 ON/OFF 상태 자동 캘리브레이션 - 밝은 픽셀 비율 방식"""
        print("\n=== 밝기 임계값 자동 설정 ===")
        print("화면이 꺼진 상태에서 5초 대기...")
        self.log_event("INFO", "캘리브레이션 시작: OFF 상태 측정 중")
        
        off_samples = []
        for i in range(150):  # 5초 동안 샘플링 (30fps 기준)
            ret, frame = self.cap.read()
            if ret:
                roi = self.get_roi(frame)
                if roi.size == 0:  # ROI가 비어있으면 스킵
                    continue
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                # 밝은 픽셀(100 이상) 비율 계산
                bright_ratio = np.sum(gray > 100) / gray.size
                off_samples.append(bright_ratio)
            time.sleep(0.033)
        
        print("✅ OFF 상태 측정 완료!")
        self.log_event("INFO", "OFF 상태 측정 완료")
        
        print("\n화면을 켜주세요...")
        print("준비되면 Enter 키를 눌러주세요...")
        self.log_event("INFO", "사용자 입력 대기 중 (Enter 키 대기)")
        input()  # 사용자가 Enter 칠 때까지 대기
        
        print("\n화면 켜진 상태에서 5초 대기...")
        self.log_event("INFO", "캘리브레이션: ON 상태 측정 중")
        
        on_samples = []
        for i in range(150):
            ret, frame = self.cap.read()
            if ret:
                roi = self.get_roi(frame)
                if roi.size == 0:  # ROI가 비어있으면 스킵
                    continue
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                bright_ratio = np.sum(gray > 100) / gray.size
                on_samples.append(bright_ratio)
            time.sleep(0.033)
        
        print("✅ ON 상태 측정 완료!")
        self.log_event("INFO", "ON 상태 측정 완료")
        
        off_avg = np.mean(off_samples)
        on_avg = np.mean(on_samples)
        
        # 히스테리시스 적용 - 두 개의 임계값 사용
        margin = (on_avg - off_avg) * 0.3
        self.threshold_off_to_on = off_avg + (on_avg - off_avg) * 0.5  # OFF->ON 전환
        self.threshold_on_to_off = off_avg + (on_avg - off_avg) * 0.3  # ON->OFF 전환
        
        self.brightness_threshold = (off_avg + on_avg) / 2  # 표시용
        self.calibration_done = True
        
        print(f"\n캘리브레이션 완료:")
        print(f"  OFF 밝은 픽셀 비율: {off_avg*100:.1f}%")
        print(f"  ON 밝은 픽셀 비율: {on_avg*100:.1f}%")
        print(f"  OFF→ON 임계값: {self.threshold_off_to_on*100:.1f}%")
        print(f"  ON→OFF 임계값: {self.threshold_on_to_off*100:.1f}%")
        print("\n모니터링을 시작합니다...\n")
        self.log_event("INFO", "캘리브레이션 완료 - 모니터링 시작", {
            "off_ratio": round(off_avg*100, 1),
            "on_ratio": round(on_avg*100, 1),
            "threshold_off_to_on": round(self.threshold_off_to_on*100, 1),
            "threshold_on_to_off": round(self.threshold_on_to_off*100, 1)
        })
    
    def get_roi(self, frame):
        """ROI 영역 추출"""
        if self.roi_set:
            # 경계 검증
            h, w = frame.shape[:2]
            y1 = max(0, min(self.roi_y1, self.roi_y2))
            y2 = min(h, max(self.roi_y1, self.roi_y2))
            x1 = max(0, min(self.roi_x1, self.roi_x2))
            x2 = min(w, max(self.roi_x1, self.roi_x2))
            
            if y2 > y1 and x2 > x1:
                return frame[y1:y2, x1:x2]
        return frame
    
    def get_screen_state(self, frame):
        """화면 상태 감지 (ON/OFF) - 밝은 픽셀 비율 + 히스테리시스 + 이동평균
        낮은 픽셀(0%) = OFF, 높은 픽셀(10%) = ON
        """
        roi = self.get_roi(frame)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # 밝은 픽셀(100 이상) 비율 계산
        bright_ratio = np.sum(gray > 100) / gray.size
        
        # 이동평균 버퍼에 추가
        self.brightness_buffer.append(bright_ratio)
        if len(self.brightness_buffer) > self.buffer_size:
            self.brightness_buffer.pop(0)
        
        # 평균 밝은 픽셀 비율로 판단
        avg_bright_ratio = np.mean(self.brightness_buffer)
        
        # 히스테리시스: 낮으면 OFF, 높으면 ON (반전)
        if self.current_state == "ON":
            # ON 상태에서 어두워지면 OFF 판정
            return "OFF" if avg_bright_ratio < self.threshold_on_to_off else "ON"
        else:
            # OFF 상태에서 밝아지면 ON 판정
            return "ON" if avg_bright_ratio > self.threshold_off_to_on else "OFF"
    
    def log_event(self, event_type, message, data=None):
        """이벤트 로그 기록"""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "message": message,
            "cycle": self.cycle_count
        }
        if data:
            log_entry["data"] = data
        
        self.logs.append(log_entry)
        
        # 1000개마다 파일 저장 후 새 파일 시작
        if len(self.logs) >= self.max_logs_per_file:
            self.save_logs()
            self.log_sequence += 1
            self.logs = []  # 로그 초기화
            self.current_log_file = os.path.join(self.session_folder, f"log_{self.log_sequence:03d}.json")
            print(f"\n📝 새 로그 파일: log_{self.log_sequence:03d}.json")
        else:
            # 실시간 저장
            self.save_logs()
        
        # 콘솔 출력
        if event_type == "FAIL":
            print(f"❌ [{log_entry['timestamp']}] {message}")
        elif event_type == "INFO":
            print(f"ℹ️  [{log_entry['timestamp']}] {message}")
        else:
            print(f"ℹ️  [{log_entry['timestamp']}] {message}")
    
    def save_logs(self):
        """로그 파일 저장"""
        with open(self.current_log_file, 'w', encoding='utf-8') as f:
            json.dump(self.logs, f, ensure_ascii=False, indent=2)
    
    def start_recording(self, frame_width, frame_height):
        """녹화 시작 - 첫 번째 파일 생성"""
        if not self.recording:
            self.recording = True
            self.recording_start_time = time.time()
            self.start_new_video_file(frame_width, frame_height)
    
    def start_new_video_file(self, frame_width, frame_height):
        """새 녹화 파일 시작"""
        # 기존 파일 닫기
        if self.video_writer:
            self.video_writer.release()
        
        self.video_sequence += 1
        self.current_video_file = os.path.join(self.session_folder, f"video_{self.video_sequence:03d}.mp4")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if actual_fps <= 0 or actual_fps > 60:
            actual_fps = 30.0
        
        self.video_writer = cv2.VideoWriter(
            self.current_video_file,
            fourcc,
            actual_fps,
            (frame_width, frame_height)
        )
        
        self.video_split_start_time = time.time()
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"\n🔴 녹화 시작: video_{self.video_sequence:03d}.mp4 (시작: {timestamp}, FPS: {actual_fps})")
        self.log_event("INFO", f"녹화 시작 - video_{self.video_sequence:03d}.mp4", {"fps": actual_fps})
    
    def stop_recording(self):
        """녹화 중지"""
        if self.recording and self.video_writer:
            self.video_writer.release()
            self.recording = False
            self.video_writer = None
            print(f"\n⏹️  녹화 중지: video_{self.video_sequence:03d}.mp4")
            self.log_event("INFO", f"녹화 중지: video_{self.video_sequence:03d}.mp4")
    
    def write_frame(self, frame):
        """프레임 녹화 - 1시간마다 자동 분할"""
        if self.recording and self.video_writer:
            # 1시간 경과 체크
            if time.time() - self.video_split_start_time >= self.max_video_duration:
                frame_height, frame_width = frame.shape[:2]
                print(f"\n⏱️  1시간 경과 - 새 녹화 파일 생성")
                self.start_new_video_file(frame_width, frame_height)
            
            self.video_writer.write(frame)
    
    def format_time(self, seconds):
        """초를 시:분:초 또는 분:초 형식으로 변환"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        if hours > 0:
            return f"{hours}시간 {minutes}분 {secs}초"
        else:
            return f"{minutes}분 {secs}초"
    
    def log_cycle(self, state, duration):
        """사이클 정보 로그 기록 (검증 없이 기록만) + 녹화 타임스탬프"""
        # 녹화 시작 이후 경과 시간 계산
        recording_elapsed = None
        recording_time_str = ""
        current_video_name = None
        video_timestamp_str = ""
        
        if self.recording_start_time:
            recording_elapsed = time.time() - self.recording_start_time
            recording_time_str = self.format_time(recording_elapsed)
            
            # 현재 녹화 파일 내에서의 위치
            if self.video_split_start_time:
                video_elapsed = time.time() - self.video_split_start_time
                video_timestamp_str = self.format_time(video_elapsed)
                current_video_name = f"video_{self.video_sequence:03d}.mp4"
        
        # 상태 판정: OFF 30초 이상 FAIL
        status = "INFO"
        message = f"{state} 지속시간: {duration:.2f}초"
        
        if state == "OFF" and duration >= 30.0:
            status = "FAIL"
            message = f"FAIL: OFF(BLACK) 상태가 30초 이상 지속됨 ({duration:.2f}초)"
            # FAIL일 때만 파일명과 위치 표시
            if current_video_name:
                message += f" [파일: {current_video_name}, 위치: {video_timestamp_str}]"
        else:
            # 정상 (PASS) - 녹화 시간만 표시
            if recording_time_str:
                message += f" [녹화 {recording_time_str}]"
        
        log_data = {
            "state": state,
            "duration": round(duration, 2)
        }
        
        if recording_elapsed is not None:
            log_data["recording_timestamp"] = round(recording_elapsed, 2)
            log_data["recording_time_formatted"] = recording_time_str
        
        # FAIL일 때만 비디오 파일 정보 추가
        if status == "FAIL" and current_video_name:
            log_data["video_file"] = current_video_name
            log_data["video_timestamp"] = round(time.time() - self.video_split_start_time, 2) if self.video_split_start_time else 0
            log_data["video_timestamp_formatted"] = video_timestamp_str
        
        self.log_event(status, message, log_data)
    
    def run(self):
        """모니터링 실행"""
        # 초기 설정
        ret, frame = self.cap.read()
        if not ret:
            print("카메라에서 프레임을 읽을 수 없습니다.")
            return
        
        self.set_roi(frame)
        self.calibrate_threshold()
        
        # 모니터링 시작
        self.log_event("INFO", "클러스터 전원 테스트 모니터링 시작")
        
        self.current_state = self.get_screen_state(frame)
        self.state_start_time = time.time()
        
        print(f"초기 상태: {self.current_state}")
        print("=" * 60)
        print("키보드 단축키:")
        print("  R 키: 녹화 시작/중지")
        print("  ESC/Q 키: 프로그램 종료")
        print("=" * 60)
        
        # 프레임 크기 확인
        frame_height, frame_width = frame.shape[:2]
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                new_state = self.get_screen_state(frame)
                current_time = time.time()
                
                # 상태 변경 감지 - 최소 1초 이상 지속되어야 유효
                if new_state != self.current_state:
                    duration = current_time - self.state_start_time
                    
                    # 1초 미만은 노이즈로 간주
                    if duration < 1.0:
                        continue
                    
                    # 사이클 로그 기록
                    self.log_cycle(self.current_state, duration)
                    
                    # 상태 전환
                    if self.current_state == "OFF" and new_state == "ON":
                        self.cycle_count += 1
                        print(f"\n--- 사이클 #{self.cycle_count} 시작 ---")
                    
                    self.current_state = new_state
                    self.state_start_time = current_time
                
                # 실시간 화면 표시
                roi = self.get_roi(frame)
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                bright_ratio = np.sum(gray > 100) / gray.size
                elapsed = current_time - self.state_start_time
                
                # 오버레이 정보
                display = frame.copy()
                # ROI 박스는 표시하지 않음 (세팅 완료 후)
                
                color = (0, 255, 0) if self.current_state == "ON" else (0, 0, 255)
                # 텍스트 색상: 검은색 (0, 0, 0)
                cv2.putText(display, f"State: {self.current_state}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                cv2.putText(display, f"Bright Pixels: {bright_ratio*100:.1f}%", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                cv2.putText(display, f"Elapsed: {elapsed:.1f}s", (10, 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                
                # Cycle 텍스트 배경 (노란색 박스)
                cycle_text = f"Cycle: #{self.cycle_count}"
                text_size = cv2.getTextSize(cycle_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                cv2.rectangle(display, (8, 130), (15 + text_size[0], 155), (0, 255, 255), -1)
                cv2.putText(display, cycle_text, (10, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                
                # 녹화 상태 표시
                if self.recording:
                    cv2.putText(display, "REC", (10, 190),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.circle(display, (80, 185), 8, (0, 0, 255), -1)
                
                cv2.imshow("Cluster Monitor", display)
                
                # 녹화 중이면 프레임 저장 (실시간)
                self.write_frame(display)
                
                # 최소 지연만 유지 (1ms)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC 키로 종료
                    break
                elif key == ord('q'):
                    break
                elif key == ord('r') or key == ord('R'):  # R 키로 녹화 시작/중지
                    if self.recording:
                        self.stop_recording()
                    else:
                        self.start_recording(frame_width, frame_height)
        
        except KeyboardInterrupt:
            print("\n\n모니터링을 중단합니다...")
        
        finally:
            self.log_event("INFO", "클러스터 전원 테스트 모니터링 종료")
            self.cleanup()
    
    def cleanup(self):
        """리소스 정리 및 최종 요약"""
        # 녹화 중이면 중지
        if self.recording:
            self.stop_recording()
        
        # 마지막 로그 저장
        if self.logs:
            self.save_logs()
        
        self.cap.release()
        cv2.destroyAllWindows()
        
        # 최종 요약 파일 생성
        summary_file = os.path.join(self.session_folder, "summary.txt")
        
        # 모든 로그 파일의 통계 집계
        total_logs = []
        for i in range(1, self.log_sequence + 1):
            log_file = os.path.join(self.session_folder, f"log_{i:03d}.json")
            if os.path.exists(log_file):
                with open(log_file, 'r', encoding='utf-8') as f:
                    total_logs.extend(json.load(f))
        
        cycle_logs = [log for log in total_logs if "duration" in log.get("data", {})]
        fail_logs = [log for log in total_logs if log["event_type"] == "FAIL"]
        pass_logs = [log for log in cycle_logs if log["event_type"] != "FAIL"]  # PASS = 사이클 로그 중 FAIL 아닌 것
        
        summary = f"""
=== 클러스터 모니터링 최종 요약 ===
세션 폴더: {self.session_folder}
총 사이클: {self.cycle_count}
총 이벤트: {len(cycle_logs)}개 (PASS + FAIL)
PASS 카운트: {len(pass_logs)}개
FAIL 카운트: {len(fail_logs)}개
총 로그 파일: {self.log_sequence}개
총 녹화 파일: {self.video_sequence}개

📝 로그 파일:
"""
        for i in range(1, self.log_sequence + 1):
            summary += f"  - log_{i:03d}.json\n"
        
        summary += f"\n🎥 녹화 파일:\n"
        for i in range(1, self.video_sequence + 1):
            summary += f"  - video_{i:03d}.mp4\n"
        
        if fail_logs:
            summary += f"\n❌ FAIL 상세:\n"
            for fail in fail_logs:
                fail_msg = fail['message']
                # 파일명과 위치 정보 추가
                if 'data' in fail:
                    data = fail['data']
                    if 'video_file' in data and 'video_timestamp_formatted' in data:
                        video_file = data['video_file']
                        video_time = data['video_timestamp_formatted']
                        # 메시지에 이미 포함되어 있으면 그대로, 없으면 추가
                        if video_file not in fail_msg:
                            fail_msg += f" [파일: {video_file}, 위치: {video_time}]"
                summary += f"  - {fail_msg}\n"
        
        # 파일 저장
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(summary)
        
        # 콘솔 출력
        print(summary)
        print(f"\n📊 요약 저장됨: {summary_file}")

if __name__ == "__main__":
    print("=" * 60)
    print("클러스터 화면 전원 테스트 모니터링 프로그램")
    print("=" * 60)
    
    # 카메라 인덱스 확인 (여러 카메라가 있을 경우)
    camera_index = 0
    if len(sys.argv) > 1:
        camera_index = int(sys.argv[1])
    
    monitor = ClusterMonitor(camera_index=camera_index, tolerance=2.0)
    monitor.run()
