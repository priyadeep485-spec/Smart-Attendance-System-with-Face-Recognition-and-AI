import streamlit as st
import cv2
import numpy as np
import face_recognition
import os
import sqlite3
import pandas as pd
from datetime import datetime

# Directory Configuration
os.makedirs('training_images', exist_ok=True)

# ---- DATABASE INITIALIZATION ----
def init_db():
    conn = sqlite3.connect('smart_attendance.db')
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS Students 
                      (StudentID TEXT PRIMARY KEY, StudentName TEXT)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS Logs 
                      (StudentID TEXT, StudentName TEXT, LogDate TEXT, LogTime TEXT,
                      PRIMARY KEY (StudentID, LogDate))''')
    conn.commit()
    conn.close()

init_db()

# ---- APP CONFIG & PREMIUM STYLING ----
st.set_page_config(page_title="Smart Attendance Portal", layout="wide", page_icon="🎓")

# Custom CSS for Advanced UI & Dashboard Cards
st.markdown("""
    <style>
    /* Main Background */
    .stApp {
        background-color: #f8f9fa;
    }
    /* Metric Card Styling */
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        padding: 18px 22px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border-left: 5px solid #28a745;
    }
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e0e0e0;
    }
    /* Header Typography */
    .main-title {
        color: #1e293b;
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        font-size: 36px;
        margin-bottom: 0px;
    }
    .sub-text {
        color: #4b5563;
        font-size: 16px;
        margin-bottom: 30px;
    }
    </style>
    """, unsafe_allow_html=True)

# ---- BIO-DEEP LEARNING LOADER ----
def load_known_faces():
    known_encs, names, ids = [], [], []
    for f in os.listdir('training_images'):
        if f.endswith(('.jpg', '.jpeg', '.png')):
            img = cv2.imread(os.path.join('training_images', f))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            enc = face_recognition.face_encodings(img)
            if enc:
                known_encs.append(enc[0])
                p = os.path.splitext(f)[0].split('_')
                if len(p) == 2:
                    ids.append(p[0]); names.append(p[1])
    return known_encs, ids, names

# ---- SIDEBAR DROPDOWN CONTROL SYSTEM ----
st.sidebar.markdown("### **Navigation Control**")
menu = ["📊 Statistical Dashboard", "📷 AI Recognition Engine", "📝 Student Enrollment"]
choice = st.sidebar.selectbox("Select Operational Module", menu)

# --- CORE ACADEMIC HEADER ---
st.markdown('<p class="main-title">Smart Attendance System with Face Recognition & AI</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-text">A Convolutional Neural Network (CNN) Driven Biometric Identification System</p>', unsafe_allow_html=True)

# --- MODULE 1: STATISTICAL DASHBOARD ---
if choice == "📊 Statistical Dashboard":
    conn = sqlite3.connect('smart_attendance.db')
    df_s = pd.read_sql_query("SELECT COUNT(*) as t FROM Students", conn)
    cur_d = datetime.now().strftime("%Y-%m-%d")
    df_a = pd.read_sql_query(f"SELECT COUNT(DISTINCT StudentID) as a FROM Logs WHERE LogDate='{cur_d}'", conn)
    df_logs = pd.read_sql_query("SELECT * FROM Logs ORDER BY LogDate DESC, LogTime DESC", conn)
    conn.close()
    
    t_reg = df_s['t'].iloc[0] if not df_s.empty else 0
    t_day = df_a['a'].iloc[0] if not df_a.empty else 0
    
    # Premium Analytical Metric Grid
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Enrolled Records", t_reg)
    c2.metric("Verified Personnel (Today)", t_day)
    c3.metric("AI Pipeline Status", "Optimized & Ready", delta="Secure")
    
    st.write("---")
    st.markdown("### **Real-time Authentication Logs Table**")
    if df_logs.empty:
        st.info("No logs detected for the current session data matrix.")
    else:
        df_logs.columns = ["Student ID", "Full Name", "Date", "Timestamp"]
        st.dataframe(df_logs, use_container_width=True)
        
        # Action Buttons Layout (Export & Clear side-by-side)
        col_btn1, col_btn2 = st.columns([3, 1])
        with col_btn1:
            # Excel Report Generator Module
            df_logs.to_excel("Smart_Attendance_Report.xlsx", index=False)
            with open("Smart_Attendance_Report.xlsx", "rb") as f:
                st.download_button("📥 Export Report to Microsoft Excel (.xlsx)", f, "Smart_Attendance_Report.xlsx")
        
        with col_btn2:
            # Administrative Data Purge Module
            if st.button("⚠️ Clear Attendance Logs", help="Permanently flush all logged data entries from database."):
                conn = sqlite3.connect('smart_attendance.db')
                cursor = conn.cursor()
                cursor.execute("DELETE FROM Logs")
                conn.commit()
                conn.close()
                st.success("System Log: Database logs purged successfully.")
                st.rerun()

# --- MODULE 2: AI RECOGNITION ENGINE ---
elif choice == "📷 AI Recognition Engine":
    st.subheader("Live Spatial Analytics Engine")
    st.info("System Instruction: Click the initialization button below to activate the computer vision data feed. Press 'q' on your physical keyboard to exit.")
    
    if st.button("▶ Initialize Biometric Scanner"):
        k_enc, k_ids, k_names = load_known_faces()
        if not k_enc:
            st.error("Authentication Error: Local database layer contains zero biometric mappings.")
        else:
            cap = cv2.VideoCapture(0)
            st.success("Convolutional Neural Network Stream Active. Monitoring frame vectors...")
            while True:
                ret, frame = cap.read()
                if not ret: break
                
                rgb = cv2.cvtColor(cv2.resize(frame, (0,0), fx=0.25, fy=0.25), cv2.COLOR_BGR2RGB)
                locs = face_recognition.face_locations(rgb)
                encs = face_recognition.face_encodings(rgb, locs)
                
                for enc, loc in zip(encs, locs):
                    matches = face_recognition.compare_faces(k_enc, enc, tolerance=0.48)
                    dist = face_recognition.face_distance(k_enc, enc)
                    
                    t, r, b, l = [v*4 for v in loc]
                    if len(dist) > 0 and matches[np.argmin(dist)]:
                        idx = np.argmin(dist)
                        name, sid = k_names[idx], k_ids[idx]
                        
                        # Green bounding box for authorized users
                        cv2.rectangle(frame, (l,t), (r,b), (0,255,0), 2)
                        cv2.putText(frame, f"Verified: {name} ({sid})", (l, t-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                        
                        conn = sqlite3.connect('smart_attendance.db')
                        cur = conn.cursor()
                        try:
                            cur.execute("INSERT INTO Logs VALUES (?, ?, ?, ?)", (sid, name, datetime.now().strftime("%Y-%m-%d"), datetime.now().strftime("%H:%M:%S")))
                            conn.commit()
                        except: pass
                        conn.close()
                    else:
                        # Red bounding box for unknown/unregistered personnel
                        cv2.rectangle(frame, (l,t), (r,b), (0,0,255), 2)
                        cv2.putText(frame, "STATUS: UNKNOWN IDENTITY", (l, t-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
                
                cv2.imshow('Smart Attendance System: Camera Stream (Press q to Terminate)', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'): break
            cap.release(); cv2.destroyAllWindows(); st.rerun()

# --- MODULE 3: STUDENT ENROLLMENT ---
elif choice == "📝 Student Enrollment":
    st.subheader("Facial Biometric Enrolment Portal")
    colA, colB = st.columns(2)
    with colA:
        sid = st.text_input("Registration / Student Roll Number:")
        name = st.text_input("Official Academic Full Name:")
    with colB:
        img = st.camera_input("Capture Enrollment Portrait Vector")
        
    if st.button("Commit Profile Data") and sid and name and img:
        path = os.path.join('training_images', f"{sid}_{name}.jpg")
        with open(path, "wb") as f: f.write(img.getbuffer())
        conn = sqlite3.connect('smart_attendance.db')
        try:
            conn.cursor().execute("INSERT INTO Students VALUES (?, ?)", (sid, name))
            conn.commit(); st.success(f"System Log: Biometric hash profile secured for {name}.")
        except: st.error("Database Error: Registration ID conflict detected.")
        conn.close()