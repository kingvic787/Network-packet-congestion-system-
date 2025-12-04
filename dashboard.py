import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import plotly.express as px

st.title("Campus Network Congestion Prediction Dashboard")



MODEL_CONFIG = {
    "Random Forest": {
        "model_path": "random_forest_model.pkl",
        "fi_path": "random_forest_feature_importance.csv",
    },
    "SVM": {
        "model_path": "svm_model.pkl",
        "fi_path": "svm_feature_importance.csv",
    },
    "Decision Tree": {
        "model_path": "decision_tree_model.pkl",
        "fi_path": "decision_tree_feature_importance.csv",
    },
}


@st.cache_resource
def load_model(model_path: str):
    """Load the trained congestion prediction model."""
    return joblib.load(model_path)

# Function to preprocess new data (copy your feature engineering here)
def preprocess(df):
    # 1. Protocol Classification
    df['Protocol_HTTP'] = df['Info'].str.contains('HTTP', case=False).astype(int)
    df['Protocol_HTTPS'] = df['Info'].str.contains('HTTPS', case=False).astype(int)
    df['Protocol_DNS'] = df['Info'].str.contains('Standard query', case=False).astype(int)
    df['Protocol_TCP'] = df['Info'].str.contains('TCP|SYN|ACK|FIN', case=False).astype(int)
    df['Protocol_TLS'] = df['Info'].str.contains('Client Hello|Server Hello|Change Cipher', case=False).astype(int)

    # 2. Connection State Features
    df['TCP_SYN'] = df['Info'].str.contains('SYN', case=False).astype(int)
    df['TCP_ACK'] = df['Info'].str.contains('ACK', case=False).astype(int)
    df['TCP_FIN'] = df['Info'].str.contains('FIN', case=False).astype(int)
    df['TCP_RST'] = df['Info'].str.contains('RST', case=False).astype(int)
    df['Is_Retransmission'] = df['Info'].str.contains('Retransmission', case=False).astype(int)
    df['Is_DupACK'] = df['Info'].str.contains('Dup ACK', case=False).astype(int)

    # 3. Traffic Pattern Features
    df['Port_443'] = df['Info'].str.contains('443', case=False).astype(int)
    df['Port_80'] = df['Info'].str.contains('80', case=False).astype(int)
    df['Port_53'] = df['Info'].str.contains('53', case=False).astype(int)
    df['Is_Google'] = df['Info'].str.contains('google|gvt2', case=False).astype(int)
    df['Is_Microsoft'] = df['Info'].str.contains('microsoft|msft', case=False).astype(int)
    df['Is_Spotify'] = df['Info'].str.contains('spotify', case=False).astype(int)

    # 4. Congestion-Related Features
    df['Has_WindowUpdate'] = df['Info'].str.contains('Window Update', case=False).astype(int)
    df['Has_FlowControl'] = df['Info'].str.contains('Win=0', case=False).astype(int)
    df['Out_of_Order'] = df['Info'].str.contains('Out-Of-Order', case=False).astype(int)
    df['Ignored_Unknown'] = df['Info'].str.contains('Ignored Unknown', case=False).astype(int)

    # 5. Security and Application Features
    df['Is_Encrypted'] = df['Info'].str.contains('Application Data|Encrypted', case=False).astype(int)
    df['Is_Handshake'] = df['Info'].str.contains('Client Hello|Server Hello', case=False).astype(int)
    df['Is_Multicast'] = df['Info'].str.contains('M-SEARCH|googlecast', case=False).astype(int)

    # 6. Campus Network Specific Features
    df['Is_Campus_Traffic'] = df['Info'].str.contains('192.168|futa.edu.ng', case=False).astype(int)
    df['Is_External_CDN'] = df['Info'].str.contains('cloudflare|akamai|amazonaws', case=False).astype(int)

    # 7. Basic preprocessing for other columns
    df['Time_diff'] = df['Time'].diff().fillna(0)

    # Encode categorical columns (NOTE: For production, use the same encoders as in training)
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    le_source = LabelEncoder()
    le_dest = LabelEncoder()
    le_protocol = LabelEncoder()
    df['Source_encoded'] = le_source.fit_transform(df['Source'])
    df['Destination_encoded'] = le_dest.fit_transform(df['Destination'])
    df['Protocol_encoded'] = le_protocol.fit_transform(df['Protocol'])

    # Scale Length (NOTE: For production, use the same scaler as in training)
    scaler = StandardScaler()
    df['Length_scaled'] = scaler.fit_transform(df[['Length']])

    # 12. Add Time-Based Features
    df['Hour'] = pd.to_datetime(df['Time']).dt.hour
    df['Minute'] = pd.to_datetime(df['Time']).dt.minute
    df['Second'] = pd.to_datetime(df['Time']).dt.second
    df['Is_Peak_Hour'] = ((df['Hour'] >= 9) & (df['Hour'] <= 17)).astype(int)
    df['Is_Evening'] = ((df['Hour'] >= 18) & (df['Hour'] <= 22)).astype(int)
    df['Is_Night'] = ((df['Hour'] >= 23) | (df['Hour'] <= 6)).astype(int)
    df['Rolling_Packet_Count'] = df.groupby(df.index // 100).size().reindex(df.index, method='ffill')
    df['Rolling_Avg_Length'] = df['Length'].rolling(window=100, min_periods=1).mean()
    df['Rolling_Protocol_Diversity'] = df['Protocol_encoded'].rolling(window=100, min_periods=1).std()

    # 11. Congestion Features (packet-level)
    df['Packet_Congestion_Score'] = (
        df['Is_Retransmission'] * 3 +
        df['Is_DupACK'] * 2 +
        df['Has_FlowControl'] * 2 +
        df['Out_of_Order'] * 1 +
        df['Has_WindowUpdate'] * 1
    )
    window_size = 100
    df['Rolling_Congestion_Score'] = df['Packet_Congestion_Score'].rolling(window=window_size, min_periods=1).mean()
    # For dashboard, we don't have future labels, so just compute up to here
    df['Is_Congested'] = (df['Rolling_Congestion_Score'] > df['Rolling_Congestion_Score'].quantile(0.7)).astype(int)

    # Assemble all features (must match training)
    engineered_features = [
        'Protocol_HTTP', 'Protocol_HTTPS', 'Protocol_DNS', 'Protocol_TCP', 'Protocol_TLS',
        'TCP_SYN', 'TCP_ACK', 'TCP_FIN', 'TCP_RST', 'Is_Retransmission', 'Is_DupACK',
        'Port_443', 'Port_80', 'Port_53', 'Is_Google', 'Is_Microsoft', 'Is_Spotify',
        'Has_WindowUpdate', 'Has_FlowControl', 'Out_of_Order', 'Ignored_Unknown',
        'Is_Encrypted', 'Is_Handshake', 'Is_Multicast', 'Is_Campus_Traffic', 'Is_External_CDN',
        'Time_diff', 'Source_encoded', 'Destination_encoded', 'Protocol_encoded', 'Length_scaled'
    ]
    additional_features = [
        'Packet_Congestion_Score', 'Rolling_Congestion_Score', 'Is_Congested',
        'Hour', 'Minute', 'Second', 'Is_Peak_Hour', 'Is_Evening', 'Is_Night',
        'Rolling_Packet_Count', 'Rolling_Avg_Length', 'Rolling_Protocol_Diversity'
    ]
    all_features = engineered_features + additional_features
    # Return only columns that exist in the input (in case of missing columns)
    features_to_use = [col for col in all_features if col in df.columns]
    # Fill any remaining NaNs with 0 (or use another strategy)
    X = df[features_to_use].fillna(0)
    return X

st.sidebar.header("Model Selection")
selected_model_name = st.sidebar.selectbox(
    "Choose prediction model",
    options=list(MODEL_CONFIG.keys()),
    index=2,  # default to Decision Tree (last one)
)

current_model_paths = MODEL_CONFIG[selected_model_name]
model = load_model(current_model_paths["model_path"])
feature_importance_path = current_model_paths["fi_path"]


st.header("Upload Network Data")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    new_data = pd.read_csv(uploaded_file)
    st.write("Sample of uploaded data:", new_data.head())

    # Preprocess the data
    X_new = preprocess(new_data)

    # Predict
    predictions = model.predict(X_new)
    new_data['Congestion_Prediction'] = predictions

    st.header("Prediction Results")
    st.write(new_data[['Congestion_Prediction']].value_counts().rename('Count').reset_index())

    # --- ALERTS ---
    congestion_rate = new_data['Congestion_Prediction'].mean()
    if congestion_rate > 0.3:
        st.error(f"⚠️ High congestion detected! {congestion_rate:.1%} of packets are congested.")
    else:
        st.success(f"✅ Congestion is under control. Only {congestion_rate:.1%} of packets are congested.")

    # --- VISUALIZATIONS ---
    # Congestion over time (by hour)
    if 'Time' in new_data.columns:
        new_data['Time'] = pd.to_datetime(new_data['Time'], errors='coerce')
        new_data['Hour'] = new_data['Time'].dt.hour
        hourly_congestion = new_data.groupby('Hour')['Congestion_Prediction'].mean()
        st.subheader("Average Congestion by Hour")
        st.line_chart(hourly_congestion)

    # Congestion by source
    if 'Source' in new_data.columns:
        top_sources = new_data.groupby('Source')['Congestion_Prediction'].mean().sort_values(ascending=False).head(10)
        st.subheader("Top 10 Sources by Congestion Rate")
        st.bar_chart(top_sources)

    # Pie chart of congestion vs. no congestion
    pie_data = new_data['Congestion_Prediction'].value_counts().rename_axis('Congestion').reset_index(name='Count')
    fig = px.pie(pie_data, values='Count', names='Congestion', title='Congestion Prediction Distribution')
    st.plotly_chart(fig)

    # Congestion by protocol
    if 'Protocol' in new_data.columns:
        protocol_congestion = new_data.groupby('Protocol')['Congestion_Prediction'].mean().sort_values(ascending=False)
        st.subheader("Congestion Rate by Protocol")
        st.bar_chart(protocol_congestion)

    # --- FEATURE IMPORTANCE ---
    st.subheader(f"Top 10 Most Important Features - {selected_model_name}")
    try:
        feature_importance = pd.read_csv(feature_importance_path)
        st.dataframe(feature_importance.head(10))
    except Exception:
        st.info(
            f"Feature importance file `{feature_importance_path}` not found or could not be loaded."
        )

    # --- DOWNLOAD BUTTONS ---
    st.header("Detailed Results")
    st.dataframe(new_data)

    st.download_button(
        label="Download Results as CSV",
        data=new_data.to_csv(index=False),
        file_name="congestion_predictions.csv",
        mime="text/csv"
    )

    # Download congested rows only
    congested = new_data[new_data['Congestion_Prediction'] == 1]
    st.download_button(
        label="Download Congested Rows Only",
        data=congested.to_csv(index=False),
        file_name="congested_rows.csv",
        mime="text/csv"
    )
else:
    st.info("Please upload a CSV file to get started.")

st.markdown("---")
st.caption("Powered by Streamlit and your ML model")
