import streamlit as st
import yaml
import tempfile
import os
import sys
import contextlib
import re
import html
import pandas as pd

# Import your class from your script
# Ensure the file is named auto_mixed_precison.py as per your setup
from auto_mixed_precison import AutoMixedPrecison

st.set_page_config(page_title="AIMET Quantizability Analyzer", layout="wide")

# --- Initialize Session State ---
if "sensitivity_results" not in st.session_state:
    st.session_state.sensitivity_results = None
if "analyzed_model" not in st.session_state:
    st.session_state.analyzed_model = None

# --- Custom Log Capturer ---
class StreamlitLogCapturer:
    def __init__(self, container):
        self.container = container
        self.log_text = ""
        self.ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')

    def write(self, text):
        text = self.ansi_escape.sub('', text)
        if '\r' in text:
            text = text.replace('\r', '')

        self.log_text += text
        
        if len(self.log_text) > 10000:
            self.log_text = "..." + self.log_text[-10000:]
            
        safe_text = html.escape(self.log_text)
        
        html_code = f"""
        <div style="
            background-color: #111418;
            color: #d4d4d4;
            padding: 15px;
            border-radius: 8px;
            height: 400px;
            overflow-y: auto;
            overflow-x: hidden;
            white-space: pre-wrap;
            word-wrap: break-word;
            font-family: 'Courier New', Courier, monospace;
            font-size: 14px;
            border: 1px solid #333;
        ">
{safe_text}
        </div>
        """
        self.container.markdown(html_code, unsafe_allow_html=True)

    def flush(self):
        pass

@contextlib.contextmanager
def st_capture_logs(container):
    capturer = StreamlitLogCapturer(container)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = capturer, capturer
    try:
        yield
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr


# --- Helper Function for Progress Tracking ---
def write_file_with_progress(uploaded_file, temp_file_path, label):
    """Writes an uploaded file to disk in chunks to update a progress bar."""
    progress_bar = st.progress(0, text=f"Preparing {label}...")
    
    uploaded_file.seek(0, os.SEEK_END)
    file_size = uploaded_file.tell()
    uploaded_file.seek(0)
    
    if file_size == 0:
        with open(temp_file_path, "wb") as f:
            pass
        progress_bar.progress(100, text=f"✅ {label} ready!")
        return temp_file_path
        
    chunk_size = max(1024 * 1024, file_size // 100) 
    bytes_written = 0
    
    with open(temp_file_path, "wb") as f:
        while True:
            chunk = uploaded_file.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            bytes_written += len(chunk)
            
            percent = min(int((bytes_written / file_size) * 100), 100)
            progress_bar.progress(percent, text=f"Writing {label} to disk... {percent}%")
            
    progress_bar.progress(100, text=f"✅ {label} successfully prepared!")
    return temp_file_path


# --- Main Window UI ---
st.title("🎯 Auto Mixed Precision Analyzer")
st.markdown("Analyze ONNX models for quantizability using AIMET, or view previously generated results.")

# Variables for execution state
start_btn = False
temp_onnx_path = None
temp_aimet_path = None
selected_model = None
act_bw = 8
param_bw = 8
group_nodes = False
io_config_dict = {}

# --- Sidebar UI (Controls & Uploads) ---
with st.sidebar:
    st.header("Workflow Mode")
    workflow_mode = st.radio("Choose Action:", ["Run New Analysis", "View Existing Results"])
    st.divider()

    if workflow_mode == "Run New Analysis":
        st.header("1. Upload Configurations")
        
        onnx_file = st.file_uploader("Upload ONNX Model", type=["onnx"])
        if onnx_file:
            st.success(f"Buffered: {onnx_file.name}", icon="📦")
            
        aimet_config_file = st.file_uploader("Upload AIMET Config (Optional)", type=["json", "yaml", "yml"])
        if aimet_config_file:
            st.success(f"Buffered: {aimet_config_file.name}", icon="📦")
            
        io_config_file = st.file_uploader("Upload IO Config", type=["yaml", "yml"])
        if io_config_file:
            st.success(f"Buffered: {io_config_file.name}", icon="📦")

        if onnx_file and io_config_file:
            try:
                io_config_dict = yaml.safe_load(io_config_file)
                model_names = list(io_config_dict.keys())
            except Exception as e:
                st.error(f"Error parsing IO Config YAML: {e}")
                model_names = []

            if model_names:
                st.divider()
                st.header("2. Model Settings")
                
                selected_model = st.selectbox("Select Model", model_names)
                act_bw = st.number_input("Activation Bitwidth", min_value=2, max_value=32, value=8, step=1)
                param_bw = st.number_input("Parameter Bitwidth", min_value=2, max_value=32, value=8, step=1)
                group_nodes = st.checkbox("Group Nodes", value=False)
                
                st.divider()
                start_btn = st.button("Start Quantizability Analysis", use_container_width=True, type="primary")
        else:
            st.info("💡 Upload ONNX and IO config files to proceed.")

    elif workflow_mode == "View Existing Results":
        st.header("Upload Results")
        results_file = st.file_uploader("Upload Sensitivity YAML", type=["yaml", "yml"])
        
        if results_file:
            try:
                loaded_results = yaml.safe_load(results_file)
                st.session_state.sensitivity_results = loaded_results
                st.session_state.analyzed_model = results_file.name.replace("_sensitivity", "").replace(".yaml", "").replace(".yml", "")
                st.success(f"Successfully loaded results for {st.session_state.analyzed_model}!")
            except Exception as e:
                st.error(f"Failed to load YAML file: {e}")
        else:
            st.info("💡 Upload a previously generated `sensitivity.yaml` file to view the tables.")


# --- Execution Logic (Only triggers in "Run New Analysis" mode) ---
if start_btn and workflow_mode == "Run New Analysis":
    progress_container = st.container()

    with st.expander("Show/Hide Terminal Logs", expanded=True):
        log_container = st.empty()

    try:
        with progress_container:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".onnx") as tmp_onnx:
                temp_onnx_path = tmp_onnx.name
            write_file_with_progress(onnx_file, temp_onnx_path, "ONNX Model")

            if aimet_config_file is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tmp_aimet:
                    temp_aimet_path = tmp_aimet.name
                write_file_with_progress(aimet_config_file, temp_aimet_path, "AIMET Config")
                aimet_target_config = temp_aimet_path
            else:
                aimet_target_config = "htp_v73"

        with st_capture_logs(log_container):
            print(f"Starting analysis for model: {selected_model}")
            
            model_io_config = io_config_dict[selected_model]
            
            analyzer = AutoMixedPrecison(
                onnx_path=temp_onnx_path,
                aimet_config=aimet_target_config,
                io_config=model_io_config,
                activation_bw=act_bw,
                param_bw=param_bw,
                group_nodes=group_nodes
            )

            st.session_state.sensitivity_results = analyzer.analyze_model()
            st.session_state.analyzed_model = selected_model
            print("\nAnalysis fully completed successfully!")

    except Exception as e:
        st.error(f"An error occurred during analysis: {e}")
        with st_capture_logs(log_container):
            print(f"\nFailed with error:\n{e}")

    finally:
        if temp_onnx_path and os.path.exists(temp_onnx_path):
            os.remove(temp_onnx_path)
        if temp_aimet_path and os.path.exists(temp_aimet_path):
            os.remove(temp_aimet_path)


# --- Results Rendering (Triggers for both modes if state is populated) ---
if st.session_state.sensitivity_results:
    st.divider()
    st.success(f"Displaying results for **{st.session_state.analyzed_model}**")
    
    results = st.session_state.sensitivity_results
    
    try:
        first_layer_name = list(results.keys())[0]
        if first_layer_name == "all":
            if len(results.keys()) > 1:
                first_layer_name = list(results.keys())[1]
                
        available_outputs = list(results[first_layer_name]["param_sensitivity"].keys())
    except (IndexError, AttributeError, KeyError):
        st.error("The loaded YAML file does not match the expected sensitivity results structure.")
        available_outputs = []
    
    if available_outputs:
        st.subheader("📊 Sensitivity Results")
        
        # Columns layout for the table controls to keep things tidy
        col1, col2 = st.columns([1, 1])
        
        with col1:
            selected_outputs = st.multiselect(
                "Select Output Tensors to Display", 
                options=available_outputs, 
                default=available_outputs
            )
            
        with col2:
            # Toggle for selecting which sensitivity view to show
            table_view = st.radio(
                "Select Sensitivity View", 
                ["Parameter Sensitivity", "Activation Sensitivity"], 
                horizontal=True
            )

        if selected_outputs:
            def build_dataframe(sensitivity_type: str) -> pd.DataFrame:
                rows = []
                for op_name, op_data in results.items():
                    row_dict = {"Layer (Op)": op_name}
                    sens_data = op_data.get(sensitivity_type, {})
                    
                    for out_tensor in selected_outputs:
                        if out_tensor in sens_data:
                            metrics = sens_data[out_tensor]
                            row_dict[f"{out_tensor} (NMSE)"] = metrics.get("nmse")
                            row_dict[f"{out_tensor} (MSE)"] = metrics.get("mse")
                            row_dict[f"{out_tensor} (Cosine Sim)"] = metrics.get("cosine_sim")
                    
                    # BUG FIX: Indented to append INSIDE the op_name loop so all rows are captured
                    rows.append(row_dict)
                    
                return pd.DataFrame(rows)

            # Render the table based on the selected toggle
            if table_view == "Parameter Sensitivity":
                st.markdown("### Parameter Sensitivity Table")
                df_param = build_dataframe("param_sensitivity")
                st.dataframe(df_param, use_container_width=True, hide_index=True)
                
            elif table_view == "Activation Sensitivity":
                st.markdown("### Activation Sensitivity Table")
                df_act = build_dataframe("act_sensitivity")
                st.dataframe(df_act, use_container_width=True, hide_index=True)

        else:
            st.warning("Please select at least one output tensor to view the tables.")

        st.divider()
        with st.expander("View Raw Sensitivity Data (JSON)", expanded=False):
            st.json(results)

        if workflow_mode == "Run New Analysis":
            yaml_output = yaml.dump(results)
            st.download_button(
                label="⬇️ Download Full Sensitivity YAML",
                data=yaml_output,
                file_name=f"{st.session_state.analyzed_model}_sensitivity.yaml",
                mime="text/yaml"
            )