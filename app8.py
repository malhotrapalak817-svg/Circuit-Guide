import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# --- 1. CONFIGURATION ---
# This must stay at the very top to avoid errors
st.set_page_config(page_title="Project Matcher AI", page_icon=":bulb:", layout="wide")

# Initialize session state for navigation
if 'page' not in st.session_state:
    st.session_state.page = "home"

# --- 2. DATA LOADING & PRICING ---
# Prices in ₹ (Adjust these as per your local shop rates)
COMP_PRICES = {
    'Resistor': 2, 'Capacitor': 5, 'LED': 5, 'Ultrasonic Sensor': 150,
    'Servo Motor': 250, 'LM386 IC': 35, 'LDR': 15, 'Transistor': 10,
    'Battery': 45, 'Microcontroller': 600
}


def load_data():
    try:
        # Looks for projects.csv in the same folder
        df = pd.read_csv('projects.csv')
        return df
    except FileNotFoundError:
        st.error(" 'projects.csv' not found! Please ensure it is in the same folder as this script.")
        return None

df = load_data()

# --- 3. PAGE 1: HOME (Inventory & Recommendations) ---
if st.session_state.page == "home":
    st.title("🔌 Circuit Guide")
    st.write("Match your hardware inventory with electronics projects using Machine Learning.")
    
    if df is not None:
        features = df.drop('Project', axis=1)
        
        # User Selection
        user_inventory = st.multiselect(
            "Select the components :", 
            options=features.columns.tolist()
        )

        
        # run this logic if the user has selected components
        if user_inventory:
            # ML Logic: Vectorization & Similarity
            user_vector = np.array([1 if col in user_inventory else 0 for col in features.columns]).reshape(1, -1)
            scores = cosine_similarity(user_vector, features)
            df['Match_Score'] = scores[0]
            
            # Create the 'recommendations' variable here
            recommendations = df.sort_values(by='Match_Score', ascending=False).head(5)

            st.divider()
            st.write("### 🎯 Top 5 Project Recommendations")
            
            # Loop through the recommendations to display top 5
            for i in range(len(recommendations)):
                project_row = recommendations.iloc[i]
                project_name = project_row['Project']
                match_percent = int(project_row['Match_Score'] * 100)
                
                # Identify components for this specific project
                required_parts = [col for col in features.columns if project_row[col] == 1]
                total_cost = sum([COMP_PRICES.get(p, 0) for p in required_parts])
                
                # UI Display using Expanders
                with st.expander(f"#{i+1}: {project_name} ({match_percent}% Match)"):
                    col_info, col_price = st.columns([2, 1])
                    with col_info:
                        st.write(f"**Required Parts:** {', '.join(required_parts)}")
                        missing = [p for p in required_parts if p not in user_inventory]
                        if missing:
                            st.info(f" Missing: {', '.join(missing)}")
                        else:
                            st.success("You have everything needed for this!")
                    with col_price:
                        st.metric("Total Build Cost", f"₹{total_cost}")

            # Prepare data for the Analytics Page
            st.session_state.recs = recommendations
            st.session_state.top_parts = [col for col in features.columns if recommendations.iloc[0][col] == 1]
            
            st.write("---")
            if st.button("📊 Project Analytics"):
                st.session_state.page = "analytics"
                st.rerun()
                
        else:
            st.info(" Select components to find the recommended projects.")
        

# --- 4. PAGE 2: ANALYTICS DASHBOARD ---
elif st.session_state.page == "analytics":
    st.title("📊 Project Analytics Dashboard")
    
    if st.button("⬅️ Return to Home"):
        st.session_state.page = "home"
        st.rerun()

    if 'recs' in st.session_state:
        recs = st.session_state.recs
        
        col_bar, col_pie = st.columns(2)
        
        with col_bar:
            st.write("### Project Recommendatios")
            fig1, ax1 = plt.subplots()
            ax1.barh(recs['Project'], recs['Match_Score'] * 100, color='#3498DB')
            ax1.set_xlabel("Match Accuracy (%)")
            plt.gca().invert_yaxis()
            st.pyplot(fig1)

        with col_pie:
            st.write("### Top Recommendation Cost Distribution")
            # Show how the cost is split for the #1 recommended project
            part_costs = [COMP_PRICES.get(p, 0) for p in st.session_state.top_parts]
            fig2, ax2 = plt.subplots()
            ax2.pie(part_costs, labels=st.session_state.top_parts, autopct='₹%1.0f')
            ax2.axis('equal') 
            st.pyplot(fig2)
            
        st.divider()
        
