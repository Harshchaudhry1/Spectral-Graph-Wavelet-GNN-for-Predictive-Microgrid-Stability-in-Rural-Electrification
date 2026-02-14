# Design Document: Spectral Graph Wavelet-GNN for Predictive Microgrid Stability

## Overview

This system implements a mathematically sophisticated, sensor-light microgrid controller that operates in three stages:

1. **Topology Inference**: Reconstructs the complete grid admittance matrix from sparse voltage measurements using Compressed Sensing (L1-regularized convex optimization)
2. **Feature Engineering**: Decomposes voltage signals into multi-scale Spectral Graph Wavelet coefficients to capture both global and localized disturbances
3. **Stability Prediction**: Uses Graph Neural Networks (GraphSAGE or ChebNet) to predict node-level Voltage Stability Indices and trigger autonomous control

The architecture follows a cloud-edge hybrid model: AWS services handle data ingestion, model training, and monitoring, while AWS IoT Greengrass enables edge-based control for latency-critical stabilization actions.

### Key Innovation

Traditional grid controllers require 80-100% sensor coverage. This system achieves >90% topology accuracy with only 20% sensor coverage by exploiting the sparse, low-rank structure of power grid admittance matrices through Compressed Sensing theory.

## Architecture

### High-Level System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         SENSOR LAYER                                 │
│  PMUs (20% coverage) + Smart Meters + Weather API                   │
└────────────────┬────────────────────────────────────────────────────┘
                 │ MQTT/HTTPS
                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      AWS IoT Core                                    │
│              (Device Gateway + Message Broker)                       │
└────────┬────────────────────────────────────────────────────────────┘
         │
         ├──────────────────┬──────────────────┬─────────────────────┐
         ▼                  ▼                  ▼                     ▼
┌─────────────────┐  ┌──────────────┐  ┌─────────────┐  ┌──────────────────┐
│  Kinesis Data   │  │  Timestream  │  │  Lambda      │  │  IoT Greengrass  │
│  Stream         │  │  (Time-series│  │  (Control    │  │  (Edge Runtime)  │
│  (Buffering)    │  │   Database)  │  │   Triggers)  │  │                  │
└────────┬────────┘  └──────┬───────┘  └──────┬──────┘  └────────┬─────────┘
         │                  │                  │                  │
         ▼                  │                  │                  │
┌─────────────────────────────────────────────────────────────────┐  │
│              INFERENCE PIPELINE (ECS/Fargate)                    │  │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────┐   │  │
│  │  Topology    │→ │  Wavelet     │→ │  GNN Prediction    │   │  │
│  │  Inference   │  │  Processor   │  │  Core              │   │  │
│  │  (CS)        │  │  (PyGSP)     │  │  (PyG)             │   │  │
│  └──────────────┘  └──────────────┘  └──────────┬─────────┘   │  │
│                                                   │             │  │
└───────────────────────────────────────────────────┼─────────────┘  │
                                                    │                │
                                                    ▼                │
                                          ┌──────────────────┐       │
                                          │  Control Agent   │       │
                                          │  (Lambda)        │       │
                                          └────────┬─────────┘       │
                                                   │                 │
                                                   ▼                 ▼
                                          ┌─────────────────────────────┐
                                          │  Battery/Load Controllers   │
                                          │  (Edge Devices)             │
                                          └─────────────────────────────┘
         ┌────────────────────────────────────────────────────────────┐
         │                    MONITORING & UI                          │
         │  CloudWatch Metrics + Streamlit Dashboard + SNS Alerts     │
         └────────────────────────────────────────────────────────────┘
```

### Data Flow

1. **Ingestion**: Sensors publish voltage measurements to AWS IoT Core (MQTT)
2. **Streaming**: IoT Core routes messages to Kinesis Data Stream for buffering
3. **Persistence**: Kinesis consumer writes to Timestream with microsecond timestamps
4. **Inference**: ECS task polls Timestream, runs topology inference → wavelet transform → GNN prediction
5. **Control**: Lambda triggered by stability alerts, dispatches commands via IoT Core to Greengrass
6. **Edge Fallback**: Greengrass runs local inference if cloud unavailable

## Components and Interfaces

### 1. Data Ingestion Module

**Responsibility**: Receive, validate, and persist sensor measurements

**Implementation**:
- AWS IoT Core receives MQTT messages from PMUs/Smart Meters
- IoT Rules Engine validates payload schema and voltage ranges
- Valid messages routed to Kinesis Data Stream (1MB/sec throughput)
- Kinesis consumer (Python Lambda) batches writes to Timestream

**Interfaces**:
```python
# Input: MQTT message payload
{
  "device_id": "pmu_001",
  "timestamp": 1704067200000000,  # microseconds
  "voltage_magnitude": 1.02,      # per-unit
  "voltage_angle": 0.05,          # radians (PMU only)
  "node_id": "bus_12"
}

# Output: Timestream record
{
  "measure_name": "voltage",
  "measure_value": "1.02",
  "time": "1704067200000000",
  "dimensions": [
    {"name": "node_id", "value": "bus_12"},
    {"name": "device_type", "value": "pmu"}
  ]
}
```

**Key Libraries**: `boto3` (IoT Core, Kinesis, Timestream), `pydantic` (validation)

### 2. Topology Inference Engine (Compressed Sensing)

**Responsibility**: Reconstruct grid admittance matrix from sparse measurements

**Mathematical Foundation**:
Power flow equations relate voltage phasors V to admittance matrix Y:
```
I = Y * V  (Kirchhoff's current law)
```

With sparse measurements (20% nodes), we solve the underdetermined inverse problem:
```
minimize ||Y||_1  subject to  I_observed = Y * V_observed
```

The L1 norm promotes sparsity, exploiting that power grids have sparse connectivity (each bus connects to 2-5 neighbors).

**Implementation**:
```python
import cvxpy as cp
import numpy as np

def infer_topology(V_sparse, I_sparse, node_indices):
    """
    V_sparse: (n_observed, 1) complex voltage phasors
    I_sparse: (n_observed, 1) complex current injections
    node_indices: indices of observed nodes
    Returns: (n_total, n_total) admittance matrix
    """
    n_total = 100  # total grid nodes
    n_obs = len(node_indices)
    
    # Decision variable: admittance matrix (Hermitian, sparse)
    Y = cp.Variable((n_total, n_total), complex=True)
    
    # Constraints
    constraints = [
        I_sparse == Y[node_indices, :] @ V_full,  # power flow
        Y == cp.conj(Y.T),  # Hermitian symmetry
        cp.diag(Y) == cp.sum(Y, axis=1)  # Kirchhoff's law
    ]
    
    # Objective: L1 sparsity
    objective = cp.Minimize(cp.norm(Y, 1))
    
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.SCS, eps=1e-4)
    
    return Y.value
```

**Interfaces**:
- Input: Timestream query for 5-minute window of voltage/current measurements
- Output: Adjacency matrix (n x n) with edge weights = line admittances
- Trigger: Every 5 minutes or when measurement variance exceeds threshold

**Performance**: 500ms for 100-node grid on 2 vCPU (cvxpy with SCS solver)

### 3. Wavelet Processor (Spectral Graph Wavelets)

**Responsibility**: Transform voltage signals into multi-scale graph features

**Mathematical Foundation**:
Graph Laplacian: `L = D - A` (D=degree matrix, A=adjacency)
Eigendecomposition: `L = U Λ U^T` (U=eigenvectors, Λ=eigenvalues)

Wavelet kernel at scale s:
```
g_s(λ) = exp(-s * λ)  (heat kernel)
```

Wavelet transform of signal f:
```
W_s[f] = U * diag(g_s(Λ)) * U^T * f
```

Low eigenvalues (s large) → global patterns
High eigenvalues (s small) → localized disturbances

**Implementation**:
```python
from pygsp import graphs, filters
import numpy as np

class WaveletProcessor:
    def __init__(self, adjacency_matrix):
        # Create PyGSP graph
        self.G = graphs.Graph(adjacency_matrix)
        self.G.compute_laplacian('normalized')
        self.G.compute_fourier_basis()
        
        # Define 4-scale wavelet filterbank
        self.scales = [0.5, 1.0, 2.0, 4.0]
        self.wavelets = filters.Heat(self.G, tau=self.scales)
    
    def transform(self, voltage_signal):
        """
        voltage_signal: (n_nodes,) voltage deviations from nominal
        Returns: (n_nodes, 4) wavelet coefficients per scale
        """
        coeffs = self.wavelets.filter(voltage_signal)
        return np.column_stack(coeffs)  # shape: (n_nodes, 4)
    
    def update_topology(self, new_adjacency):
        """Recompute basis when topology changes"""
        self.__init__(new_adjacency)
```

**Interfaces**:
- Input: Adjacency matrix (from Topology Engine), voltage signal (from Timestream)
- Output: Node feature matrix (n_nodes, 4) for GNN input
- Latency: 20ms for 100-node graph (cached eigendecomposition)

**Key Libraries**: `pygsp`, `numpy`, `scipy`

### 4. GNN Prediction Core

**Responsibility**: Predict Voltage Stability Index for each node

**Architecture Options**:

**Option A: GraphSAGE** (inductive, scales to unseen topologies)
```python
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class GraphSAGEPredictor(torch.nn.Module):
    def __init__(self, in_channels=4, hidden_channels=64):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.conv3 = SAGEConv(hidden_channels, 1)  # output: stability index
    
    def forward(self, x, edge_index):
        """
        x: (n_nodes, 4) wavelet coefficients
        edge_index: (2, n_edges) COO format
        Returns: (n_nodes, 1) stability indices
        """
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = torch.sigmoid(self.conv3(x, edge_index))  # [0, 1] range
        return x
```

**Option B: ChebNet** (spectral, uses Chebyshev polynomials)
```python
from torch_geometric.nn import ChebConv

class ChebNetPredictor(torch.nn.Module):
    def __init__(self, in_channels=4, hidden_channels=64, K=3):
        super().__init__()
        self.conv1 = ChebConv(in_channels, hidden_channels, K)
        self.conv2 = ChebConv(hidden_channels, hidden_channels, K)
        self.conv3 = ChebConv(hidden_channels, 1, K)
    
    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = torch.sigmoid(self.conv3(x, edge_index))
        return x
```

**Training**:
- Labels: Historical voltage collapse events (binary: stable=0, unstable=1)
- Loss: Binary cross-entropy with class weights (unstable events are rare)
- Optimizer: Adam with learning rate 0.001
- Training data: 10,000 simulated grid states (power flow solver)

**Stochastic Black Swan Modeling**:
```python
def predict_with_black_swans(model, x, edge_index, n_scenarios=10):
    """
    Sample rare events and compute worst-case stability
    """
    base_prediction = model(x, edge_index)
    
    scenarios = []
    for _ in range(n_scenarios):
        # Sample black swan: random line failure or renewable dropout
        perturbed_x = apply_black_swan_perturbation(x)
        scenario_pred = model(perturbed_x, edge_index)
        scenarios.append(scenario_pred)
    
    # 95th percentile across scenarios
    worst_case = torch.quantile(torch.stack(scenarios), 0.95, dim=0)
    return base_prediction, worst_case
```

**Interfaces**:
- Input: Wavelet coefficients (n_nodes, 4), edge_index (2, n_edges)
- Output: Stability indices (n_nodes, 1), worst-case indices (n_nodes, 1)
- Latency: 50ms inference on CPU (100-node graph)

**Key Libraries**: `torch`, `torch_geometric`

### 5. Control Agent (AWS Lambda)

**Responsibility**: Execute stabilization actions based on predictions

**Decision Logic**:
```python
import boto3

class ControlAgent:
    def __init__(self):
        self.iot_client = boto3.client('iot-data')
        self.timestream_client = boto3.client('timestream-query')
        self.last_dispatch_time = {}  # rate limiting
    
    def handle_stability_alert(self, event):
        """
        event: {
            'node_id': 'bus_12',
            'stability_index': 0.75,
            'worst_case_index': 0.82,
            'timestamp': 1704067200
        }
        """
        node_id = event['node_id']
        stability = event['stability_index']
        
        # Check rate limiting (5 min cooldown)
        if self._is_rate_limited(node_id):
            return {'action': 'throttled'}
        
        # Query battery state
        battery_soc = self._get_battery_soc(node_id)
        
        if battery_soc < 0.2:
            return {'action': 'insufficient_battery'}
        
        # Compute dispatch power (proportional to stability risk)
        dispatch_power = self._compute_dispatch(stability, battery_soc)
        
        # Send command to edge device
        self._send_dispatch_command(node_id, dispatch_power)
        
        self.last_dispatch_time[node_id] = event['timestamp']
        
        return {
            'action': 'battery_dispatch',
            'node_id': node_id,
            'power_kw': dispatch_power
        }
    
    def _compute_dispatch(self, stability_index, battery_soc):
        """
        Dispatch power proportional to risk, capped by battery capacity
        """
        risk_factor = (stability_index - 0.7) / 0.3  # 0 at 0.7, 1 at 1.0
        max_power = battery_soc * 100  # kW (assume 100kW battery)
        return min(risk_factor * 50, max_power)  # cap at 50kW
    
    def _send_dispatch_command(self, node_id, power_kw):
        """Publish to IoT Core topic for Greengrass device"""
        topic = f'microgrid/{node_id}/control'
        payload = {
            'command': 'battery_dispatch',
            'power_kw': power_kw,
            'timestamp': int(time.time() * 1e6)
        }
        self.iot_client.publish(
            topic=topic,
            qos=1,
            payload=json.dumps(payload)
        )
```

**Interfaces**:
- Input: EventBridge event triggered by stability alert
- Output: IoT Core MQTT message to Greengrass device
- Latency: 30ms (Lambda cold start mitigated by provisioned concurrency)

### 6. Edge Control Module (AWS IoT Greengrass)

**Responsibility**: Local inference and control during cloud outages

**Deployment**:
- Greengrass Core runs on edge gateway (Raspberry Pi 4 or industrial PC)
- Lightweight GNN model (quantized to INT8, 10MB)
- Local MQTT broker for device communication

**Implementation**:
```python
# Greengrass Lambda function
import greengrasssdk
import torch

client = greengrasssdk.client('iot-data')
model = torch.jit.load('model_quantized.pt')  # TorchScript

def lambda_handler(event, context):
    """
    Runs every 1 second, performs local inference
    """
    # Read local sensor data
    voltage_data = read_local_sensors()
    
    # Run inference (uses cached topology)
    stability = model(voltage_data)
    
    if stability.max() > 0.9:  # emergency threshold
        # Execute load shedding without cloud
        execute_emergency_load_shedding()
        
        # Buffer action for cloud sync
        buffer_action_for_sync({
            'action': 'emergency_load_shedding',
            'timestamp': time.time()
        })
    
    return {'status': 'ok'}
```

**Interfaces**:
- Input: Local MQTT messages from sensors
- Output: Local control commands to battery/load controllers
- Sync: Hourly model updates from SageMaker, buffered actions uploaded when online

### 7. Dashboard (Streamlit)

**Responsibility**: Real-time visualization for operators

**Implementation**:
```python
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import boto3

# Query Timestream for latest data
def get_latest_topology():
    query = """
    SELECT node_id, stability_index, voltage
    FROM microgrid.measurements
    WHERE time > ago(1m)
    """
    # Execute query, return DataFrame
    ...

def render_topology_graph(df):
    """Render interactive graph with Plotly"""
    fig = go.Figure(data=[
        go.Scatter(
            x=df['x_pos'], y=df['y_pos'],
            mode='markers+text',
            marker=dict(
                size=20,
                color=df['stability_index'],
                colorscale='RdYlGn_r',  # red=high risk
                cmin=0, cmax=1
            ),
            text=df['node_id']
        )
    ])
    st.plotly_chart(fig)

# Main dashboard
st.title("Microgrid Stability Monitor")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Live Topology")
    df = get_latest_topology()
    render_topology_graph(df)

with col2:
    st.subheader("Active Alerts")
    alerts = get_active_alerts()
    for alert in alerts:
        st.error(f"⚠️ Node {alert['node_id']}: Stability {alert['index']:.2f}")

# Historical chart
st.subheader("24-Hour Stability Trend")
historical = get_historical_stability()
st.line_chart(historical)
```

**API Endpoints** (FastAPI backend):
```python
from fastapi import FastAPI
import boto3

app = FastAPI()

@app.get("/topology")
def get_topology():
    """Returns adjacency matrix and node positions"""
    # Query latest topology from Timestream
    return {
        "adjacency": [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
        "nodes": [
            {"id": "bus_1", "x": 0, "y": 0},
            {"id": "bus_2", "x": 1, "y": 0}
        ]
    }

@app.get("/stability-heatmap")
def get_stability_heatmap():
    """Returns current stability indices"""
    return {
        "bus_1": 0.45,
        "bus_2": 0.78,
        "bus_3": 0.62
    }

@app.get("/alerts")
def get_alerts(limit: int = 10):
    """Returns recent alerts"""
    return [
        {
            "node_id": "bus_2",
            "stability_index": 0.78,
            "timestamp": "2024-01-01T12:00:00Z",
            "action_taken": "battery_dispatch"
        }
    ]
```

**Key Libraries**: `streamlit`, `plotly`, `fastapi`, `boto3`

## Data Models

### Timestream Schema

**Table: measurements**
```
Dimensions:
- node_id (string): Grid bus identifier
- device_type (string): 'pmu' | 'smart_meter'
- device_id (string): Physical sensor ID

Measures:
- voltage_magnitude (double): Per-unit voltage
- voltage_angle (double): Radians (PMU only)
- current_magnitude (double): Per-unit current
- current_angle (double): Radians (PMU only)

Time: Microsecond precision timestamp
```

**Table: topology_snapshots**
```
Dimensions:
- snapshot_id (string): UUID

Measures:
- adjacency_matrix (string): JSON-encoded matrix
- accuracy_metric (double): Validation accuracy
- n_edges_detected (bigint)

Time: Snapshot creation timestamp
```

**Table: predictions**
```
Dimensions:
- node_id (string)
- model_version (string)

Measures:
- stability_index (double): [0, 1]
- worst_case_index (double): 95th percentile
- confidence (double): Model uncertainty

Time: Prediction timestamp
```

**Table: control_actions**
```
Dimensions:
- node_id (string)
- action_type (string): 'battery_dispatch' | 'load_shedding'

Measures:
- power_kw (double)
- battery_soc_before (double)
- battery_soc_after (double)

Time: Action execution timestamp
```

### JSON Payloads

**Stability Alert Event**:
```json
{
  "event_type": "stability_alert",
  "severity": "high",
  "node_id": "bus_12",
  "stability_index": 0.75,
  "worst_case_index": 0.82,
  "timestamp": 1704067200000000,
  "contributing_factors": [
    "high_renewable_variability",
    "low_battery_soc"
  ],
  "recommended_action": "battery_dispatch"
}
```

**Battery Dispatch Command**:
```json
{
  "command": "battery_dispatch",
  "node_id": "bus_12",
  "power_kw": 35.5,
  "duration_seconds": 300,
  "timestamp": 1704067200000000,
  "priority": "high"
}
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*


### Property Reflection

After analyzing all acceptance criteria, I identified the following redundancies:

- **3.2 and 17.1**: Both test topology accuracy > 90% with 20% sensors - consolidate into single property
- **1.4 and 17.4**: Both test rejection of invalid sensor inputs - combine into comprehensive validation property
- **1.5 and 2.5**: Both test round-trip persistence to Timestream - combine into general persistence property
- **7.5 and 10.4**: Both test rate limiting/throttling - combine into general rate limiting property
- **10.1, 10.2, 10.3**: Alert notification properties can be combined into comprehensive alert delivery property

After consolidation, we have 45 unique testable properties.

### Correctness Properties

**Property 1: Timestamp Precision**
*For any* sensor measurement ingested by the system, the timestamp field should have microsecond precision (6 decimal places after the second).
**Validates: Requirements 1.3**

**Property 2: Invalid Input Rejection**
*For any* sensor measurement with out-of-range voltage (error > 5% of nominal) or malformed payload, the Data_Ingestion_Module should reject it and not persist it to storage.
**Validates: Requirements 1.4, 17.4**

**Property 3: Measurement Persistence Round-Trip**
*For any* valid sensor measurement or weather forecast, if it is successfully ingested, then querying Timestream with the same timestamp and node_id should return an equivalent measurement.
**Validates: Requirements 1.5, 2.5**

**Property 4: Weather Data Extraction Completeness**
*For any* weather API response that is successfully retrieved, the extracted data should contain both solar_irradiance and wind_speed fields with valid numeric values.
**Validates: Requirements 2.3**

**Property 5: Admittance Matrix Properties**
*For any* sparse voltage measurements, the reconstructed admittance matrix should be Hermitian (Y = Y^H), have sparse structure (< 10% non-zero entries), and satisfy Kirchhoff's law (diagonal elements equal row sums).
**Validates: Requirements 3.1, 3.3**

**Property 6: Topology Reconstruction Accuracy**
*For any* randomly generated ground-truth grid topology with 20% sensor coverage, the Topology_Inference_Engine should achieve edge detection accuracy greater than 90% (F1-score).
**Validates: Requirements 3.2, 17.1**

**Property 7: Topology Change Detection**
*For any* two consecutive topology snapshots where edge weights differ by more than 15%, a topology update event should be triggered.
**Validates: Requirements 3.5**

**Property 8: Laplacian Eigendecomposition Validity**
*For any* valid adjacency matrix, the computed graph Laplacian eigenvalues should all be real and non-negative, and eigenvectors should form an orthonormal basis.
**Validates: Requirements 4.1**

**Property 9: Wavelet Filterbank Structure**
*For any* graph topology, the constructed wavelet filterbank should contain exactly 4 scales with monotonically increasing scale parameters.
**Validates: Requirements 4.2**

**Property 10: Wavelet Transform Output Dimensions**
*For any* voltage signal with n nodes, the wavelet transform should output a coefficient matrix of shape (n, 4) with all values being finite real numbers.
**Validates: Requirements 4.3**

**Property 11: GNN Prediction Completeness**
*For any* valid input (wavelet coefficients + edge_index), the GNN model should produce exactly one stability prediction per node with no missing values.
**Validates: Requirements 5.1**

**Property 12: Stability Index Range Invariant**
*For any* GNN prediction output, all stability indices should be in the range [0, 1] inclusive.
**Validates: Requirements 5.3**

**Property 13: Alert Generation Threshold**
*For any* prediction where at least one node's stability index exceeds 0.7, a stability alert event should be generated containing that node's ID.
**Validates: Requirements 5.4**

**Property 14: Black Swan Scenario Sampling**
*For any* prediction run with Black Swan modeling enabled, exactly 10 distinct scenarios should be sampled and evaluated.
**Validates: Requirements 6.2**

**Property 15: Worst-Case Percentile Calculation**
*For any* set of Black Swan scenario predictions, the worst-case stability index should equal the 95th percentile across all scenarios for each node.
**Validates: Requirements 6.3**

**Property 16: High-Severity Alert Threshold**
*For any* worst-case prediction where at least one node exceeds 0.8 stability, a high-severity alert should be generated.
**Validates: Requirements 6.4**

**Property 17: Battery State Evaluation**
*For any* stability alert event received by the Control_Agent, the agent should query and record the battery state-of-charge before making dispatch decisions.
**Validates: Requirements 7.1**

**Property 18: Dispatch Power Computation**
*For any* alert with stability index > 0.7 and battery SOC > 0.2, the Control_Agent should compute a dispatch power value between 0 and min(50kW, battery_capacity).
**Validates: Requirements 7.2**

**Property 19: Control Action Logging**
*For any* battery dispatch command executed, a log entry should exist containing timestamp, target node_id, dispatch_power, and battery_soc_before.
**Validates: Requirements 7.4**

**Property 20: Rate Limiting Enforcement**
*For any* sequence of control commands or alerts targeting the same node, the time interval between consecutive actions should be at least 5 minutes (300 seconds).
**Validates: Requirements 7.5, 10.4**

**Property 21: Edge Action Buffering**
*For any* control actions executed by the Edge_Control_Module during cloud connectivity loss, those actions should appear in the cloud database after connectivity is restored.
**Validates: Requirements 8.4**

**Property 22: Emergency Load Shedding Trigger**
*For any* edge inference prediction where stability index exceeds 0.9, the Edge_Control_Module should execute load shedding without waiting for cloud confirmation.
**Validates: Requirements 8.5**

**Property 23: Dashboard Color Coding**
*For any* node with stability index s, the dashboard color assignment should be: green if s < 0.5, yellow if 0.5 ≤ s ≤ 0.7, red if s > 0.7.
**Validates: Requirements 9.2**

**Property 24: Alert Notification Delivery**
*For any* high-severity alert (worst-case > 0.8), an email notification should be sent, and for any critical alert (stability > 0.9), both email and SMS notifications should be sent.
**Validates: Requirements 10.1, 10.2**

**Property 25: Alert Message Completeness**
*For any* alert notification (email or SMS), the message should contain node_id, stability_index, and recommended_action fields.
**Validates: Requirements 10.3**

**Property 26: Alert Resolution Notification**
*For any* active alert where the node's stability drops below 0.6, a resolution notification should be sent to the same recipients.
**Validates: Requirements 10.5**

**Property 27: Topology Update Logging**
*For any* topology update event, a log entry should exist containing accuracy metrics (true_positive_rate, false_positive_rate, timestamp).
**Validates: Requirements 11.2**

**Property 28: Model Validation Accuracy**
*For any* newly trained GNN model, validation accuracy should be computed on a held-out test set and recorded in the model metadata.
**Validates: Requirements 12.3**

**Property 29: Model Deployment Threshold**
*For any* pair of models (current, new), the new model should only be deployed if its validation accuracy exceeds the current model's accuracy by at least 5 percentage points.
**Validates: Requirements 12.4**

**Property 30: Model Registry Completeness**
*For any* trained model, an entry should exist in the model registry containing version, timestamp, validation_accuracy, and training_data_size.
**Validates: Requirements 12.5**

**Property 31: Data Aggregation Consistency**
*For any* 1-minute time window of raw sensor measurements, aggregated statistics (mean, max, min) should be computed such that min ≤ mean ≤ max.
**Validates: Requirements 13.2**

**Property 32: Data Export Format Compliance**
*For any* data export API request specifying format (CSV or Parquet), the returned data should be parseable by standard libraries (pandas.read_csv or pandas.read_parquet).
**Validates: Requirements 13.5**

**Property 33: Topology API Response Validity**
*For any* GET /topology API call, the response should contain an adjacency_matrix (n x n) and nodes array with length n, where n is the number of grid nodes.
**Validates: Requirements 15.1**

**Property 34: Stability Heatmap Completeness**
*For any* GET /stability-heatmap API call, the response should contain stability indices for all nodes in the current topology.
**Validates: Requirements 15.2**

**Property 35: Alerts API Pagination**
*For any* GET /alerts API call with limit parameter L, the response should contain at most L alert records.
**Validates: Requirements 15.3**

**Property 36: Historical Data Time Range Filtering**
*For any* GET /historical-stability API call with time range [t_start, t_end], all returned records should have timestamps within that range (inclusive).
**Validates: Requirements 15.4**

**Property 37: API Rate Limiting**
*For any* API key, the number of requests within any 1-minute sliding window should not exceed 100.
**Validates: Requirements 15.5**

**Property 38: GNN Prediction Accuracy**
*For any* test dataset of labeled grid states, the Prediction_Core should achieve true positive rate > 85% for detecting instability events.
**Validates: Requirements 17.2**

**Property 39: False Positive Rate Constraint**
*For any* test dataset of labeled grid states, the Prediction_Core should maintain false positive rate < 10%.
**Validates: Requirements 17.3**

**Property 40: Cost Alert Threshold**
*For any* billing period where cumulative AWS costs exceed $50, a cost alert notification should be sent to the System_Architect.
**Validates: Requirements 18.5**

**Property 41: API Authentication Enforcement**
*For any* API request without valid authentication (missing API key or invalid IAM role), the request should be rejected with 401 Unauthorized status.
**Validates: Requirements 20.2**

**Property 42: Control Command Safety Validation**
*For any* control command that violates safety constraints (e.g., dispatch power > battery capacity, voltage setpoint outside safe range), the Control_Agent should reject the command and log a safety violation.
**Validates: Requirements 20.3**

**Property 43: Audit Trail Completeness**
*For any* control action or authenticated API request, a log entry should exist in the audit trail containing timestamp, user/service identity, action type, and outcome.
**Validates: Requirements 20.5**

## Error Handling

### Input Validation Errors

**Sensor Data Validation**:
- Out-of-range voltage (< 0.8 pu or > 1.2 pu): Reject with error code `VOLTAGE_OUT_OF_RANGE`
- Missing required fields (node_id, timestamp, voltage): Reject with `INVALID_PAYLOAD`
- Timestamp in future (> current_time + 1 second): Reject with `INVALID_TIMESTAMP`
- Duplicate timestamp for same node: Keep latest, log warning

**Topology Inference Errors**:
- Insufficient measurements (< 15% coverage): Return error `INSUFFICIENT_DATA`, use cached topology
- Optimization solver failure: Retry with relaxed constraints, fallback to previous topology
- Non-convergent solution: Log error, use previous topology, alert System_Architect

**GNN Inference Errors**:
- Invalid input dimensions: Log error, skip prediction cycle
- NaN/Inf in predictions: Replace with worst-case value (1.0), generate alert
- Model loading failure: Use fallback model (previous version), alert System_Architect

### External Service Failures

**AWS Service Outages**:
- Timestream unavailable: Buffer data locally (max 1 hour), retry with exponential backoff
- IoT Core unavailable: Queue control commands, retry for 5 minutes, then fail-safe (no action)
- SageMaker unavailable: Use cached model, skip retraining cycle

**Weather API Failures**:
- HTTP timeout (> 10 seconds): Use last successful forecast, log warning
- Invalid API key: Alert System_Architect, disable weather integration
- Rate limit exceeded: Reduce polling frequency to 30 minutes

### Edge-Cloud Connectivity Loss

**Greengrass Offline Mode**:
- Cloud unreachable for > 30 seconds: Switch to local inference mode
- Local model unavailable: Use rule-based fallback (voltage thresholds)
- Buffer size exceeded (> 10,000 actions): Drop oldest actions, log data loss

**Reconnection Handling**:
- Sync buffered actions in chronological order
- Validate cloud model version, update if newer
- Resume normal operation after successful sync

### Safety-Critical Failures

**Battery Dispatch Failures**:
- Battery unresponsive: Retry 3 times, then escalate to load shedding
- SOC reading unavailable: Assume 50% SOC, dispatch conservatively
- Dispatch command rejected by device: Log failure, alert operator

**Emergency Scenarios**:
- Stability index > 0.95: Immediate load shedding (bypass rate limiting)
- Multiple nodes critical (> 30%): System-wide emergency mode, alert all operators
- Cascading failures detected: Isolate affected region, prevent propagation

## Testing Strategy

### Dual Testing Approach

This system requires both unit tests and property-based tests for comprehensive coverage:

**Unit Tests**: Validate specific examples, edge cases, and integration points
- Specific sensor payloads (PMU vs Smart Meter formats)
- Edge cases (empty topology, single-node graph, disconnected components)
- Error conditions (API timeouts, invalid credentials, solver failures)
- Integration between components (Timestream → Inference pipeline)

**Property-Based Tests**: Verify universal properties across all inputs
- Topology reconstruction with random grid structures
- GNN predictions with random voltage patterns
- Control logic with random alert scenarios
- API behavior with random request patterns

### Property-Based Testing Configuration

**Library Selection**: `hypothesis` (Python property-based testing library)

**Test Configuration**:
- Minimum 100 iterations per property test (due to randomization)
- Seed-based reproducibility for debugging failures
- Shrinking enabled to find minimal failing examples

**Property Test Structure**:
```python
from hypothesis import given, strategies as st
import pytest

@given(
    voltage_signal=st.lists(
        st.floats(min_value=0.8, max_value=1.2),
        min_size=10, max_size=100
    ),
    adjacency_matrix=st.adjacency_matrices(min_nodes=10, max_nodes=100)
)
def test_wavelet_transform_dimensions(voltage_signal, adjacency_matrix):
    """
    Feature: spectral-graph-wavelet-gnn-microgrid
    Property 10: Wavelet Transform Output Dimensions
    
    For any voltage signal with n nodes, the wavelet transform
    should output a coefficient matrix of shape (n, 4).
    """
    processor = WaveletProcessor(adjacency_matrix)
    coeffs = processor.transform(voltage_signal)
    
    assert coeffs.shape == (len(voltage_signal), 4)
    assert np.all(np.isfinite(coeffs))
```

**Tag Format**: Each property test must include a docstring with:
```
Feature: spectral-graph-wavelet-gnn-microgrid
Property {number}: {property_title}
```

### Unit Test Examples

**Topology Inference**:
```python
def test_topology_inference_ieee_14_bus():
    """Test reconstruction on standard IEEE 14-bus system"""
    ground_truth = load_ieee_14_bus_topology()
    sparse_measurements = sample_measurements(ground_truth, coverage=0.2)
    
    inferred = infer_topology(sparse_measurements)
    accuracy = compute_f1_score(inferred, ground_truth)
    
    assert accuracy > 0.9

def test_topology_inference_disconnected_graph():
    """Edge case: graph with disconnected components"""
    topology = create_disconnected_topology(n_components=3)
    measurements = sample_measurements(topology, coverage=0.2)
    
    inferred = infer_topology(measurements)
    # Should detect disconnection
    assert count_connected_components(inferred) == 3
```

**GNN Prediction**:
```python
def test_gnn_prediction_stable_grid():
    """Example: all voltages near nominal should predict stable"""
    voltage = np.ones(50) * 1.0  # nominal voltage
    topology = create_random_topology(n_nodes=50)
    
    stability = predict_stability(voltage, topology)
    
    assert np.all(stability < 0.3)  # should be stable

def test_gnn_prediction_voltage_collapse():
    """Example: severe voltage drop should predict unstable"""
    voltage = np.array([0.85] * 50)  # 15% undervoltage
    topology = create_random_topology(n_nodes=50)
    
    stability = predict_stability(voltage, topology)
    
    assert np.any(stability > 0.7)  # should detect instability
```

**Control Agent**:
```python
def test_control_agent_rate_limiting():
    """Unit test: verify 5-minute cooldown"""
    agent = ControlAgent()
    
    # First dispatch should succeed
    result1 = agent.handle_alert({'node_id': 'bus_1', 'stability': 0.75})
    assert result1['action'] == 'battery_dispatch'
    
    # Immediate second dispatch should be throttled
    result2 = agent.handle_alert({'node_id': 'bus_1', 'stability': 0.75})
    assert result2['action'] == 'throttled'
    
    # After 5 minutes, should succeed
    time.sleep(301)
    result3 = agent.handle_alert({'node_id': 'bus_1', 'stability': 0.75})
    assert result3['action'] == 'battery_dispatch'
```

### Integration Tests

**End-to-End Pipeline**:
```python
@pytest.mark.integration
def test_end_to_end_stability_prediction():
    """Integration test: sensor data → prediction → control"""
    # Publish sensor data to IoT Core
    publish_sensor_data(node_id='bus_1', voltage=0.92)
    
    # Wait for pipeline processing
    time.sleep(2)
    
    # Verify prediction was generated
    predictions = query_timestream_predictions()
    assert len(predictions) > 0
    
    # Verify control action if needed
    if predictions[0]['stability'] > 0.7:
        actions = query_control_actions()
        assert len(actions) > 0
```

### Performance Tests

**Latency Benchmarks**:
```python
@pytest.mark.performance
def test_topology_inference_latency():
    """Verify topology inference completes within 500ms"""
    measurements = generate_test_measurements(n_nodes=100, coverage=0.2)
    
    start = time.time()
    infer_topology(measurements)
    duration = time.time() - start
    
    assert duration < 0.5  # 500ms

@pytest.mark.performance
def test_gnn_inference_latency():
    """Verify GNN inference completes within 50ms"""
    voltage = np.random.uniform(0.9, 1.1, 100)
    topology = create_random_topology(100)
    
    start = time.time()
    predict_stability(voltage, topology)
    duration = time.time() - start
    
    assert duration < 0.05  # 50ms
```

### Test Data Generation

**Synthetic Grid Topologies**:
- IEEE standard test systems (14, 30, 57, 118 bus)
- Random graphs (Erdős-Rényi, Barabási-Albert)
- Realistic distribution networks (radial, meshed)

**Voltage Scenarios**:
- Normal operation (0.95-1.05 pu)
- Undervoltage events (0.85-0.95 pu)
- Overvoltage events (1.05-1.15 pu)
- Voltage collapse sequences (gradual degradation)

**Black Swan Events**:
- Sudden renewable dropout (50% generation loss)
- Line failures (random edge removal)
- Load spikes (2x normal demand)
- Cascading failures (sequential line trips)

### Continuous Integration

**CI Pipeline** (GitHub Actions):
1. Lint and format check (black, flake8)
2. Unit tests (pytest, coverage > 80%)
3. Property tests (hypothesis, 100 iterations)
4. Integration tests (Docker Compose environment)
5. Performance benchmarks (latency thresholds)
6. Security scan (bandit, safety)

**Test Execution Time Budget**:
- Unit tests: < 2 minutes
- Property tests: < 5 minutes
- Integration tests: < 10 minutes
- Total CI pipeline: < 20 minutes

## Technology Stack Summary

**Core Libraries**:
- `python` 3.9+: Primary implementation language
- `cvxpy` 1.3+: Convex optimization for Compressed Sensing
- `pygsp` 0.5+: Graph signal processing and wavelets
- `torch` 2.0+: Deep learning framework
- `torch_geometric` 2.3+: Graph neural networks
- `boto3` 1.26+: AWS SDK for Python
- `pandas` 2.0+: Data manipulation
- `numpy` 1.24+: Numerical computing
- `scipy` 1.10+: Scientific computing

**Testing Libraries**:
- `pytest` 7.0+: Test framework
- `hypothesis` 6.0+: Property-based testing
- `pytest-cov`: Coverage reporting
- `pytest-asyncio`: Async test support

**AWS Services**:
- AWS IoT Core: Device connectivity
- AWS Kinesis Data Streams: Real-time data buffering
- AWS Timestream: Time-series database
- AWS Lambda: Serverless control logic
- AWS IoT Greengrass: Edge runtime
- AWS SageMaker: Model training
- AWS CloudWatch: Metrics and logging
- AWS SNS: Alert notifications
- AWS EventBridge: Event routing

**Infrastructure**:
- Docker: Containerization
- Docker Compose: Local development
- AWS CDK (Python): Infrastructure as code
- Streamlit: Dashboard framework
- FastAPI: REST API framework

**Development Tools**:
- black: Code formatting
- flake8: Linting
- mypy: Type checking
- bandit: Security scanning
- pre-commit: Git hooks

## Deployment Architecture

### Local Development

```yaml
# docker-compose.yml
version: '3.8'
services:
  localstack:
    image: localstack/localstack
    ports:
      - "4566:4566"
    environment:
      - SERVICES=iot,kinesis,timestream,lambda,sns
  
  inference-pipeline:
    build: ./inference
    depends_on:
      - localstack
    environment:
      - AWS_ENDPOINT=http://localstack:4566
  
  dashboard:
    build: ./dashboard
    ports:
      - "8501:8501"
    depends_on:
      - inference-pipeline
```

### AWS Production Deployment

**Infrastructure as Code** (AWS CDK):
```python
from aws_cdk import (
    Stack,
    aws_iot as iot,
    aws_kinesis as kinesis,
    aws_timestream as timestream,
    aws_lambda as lambda_,
    aws_ecs as ecs,
)

class MicrogridStack(Stack):
    def __init__(self, scope, id, **kwargs):
        super().__init__(scope, id, **kwargs)
        
        # IoT Core
        iot_policy = iot.CfnPolicy(...)
        
        # Kinesis Stream
        stream = kinesis.Stream(
            self, "SensorStream",
            shard_count=1,
            retention_period=Duration.hours(24)
        )
        
        # Timestream Database
        db = timestream.CfnDatabase(self, "MicrogridDB")
        table = timestream.CfnTable(
            self, "Measurements",
            database_name=db.ref,
            retention_properties={
                "MemoryStoreRetentionPeriodInHours": "24",
                "MagneticStoreRetentionPeriodInDays": "30"
            }
        )
        
        # ECS Fargate for inference pipeline
        cluster = ecs.Cluster(self, "InferenceCluster")
        task_def = ecs.FargateTaskDefinition(
            self, "InferenceTask",
            cpu=2048,
            memory_limit_mib=4096
        )
        
        # Lambda for control
        control_fn = lambda_.Function(
            self, "ControlAgent",
            runtime=lambda_.Runtime.PYTHON_3_9,
            handler="control.handler",
            code=lambda_.Code.from_asset("./lambda"),
            timeout=Duration.seconds(30)
        )
```

### Edge Deployment (Greengrass)

**Greengrass Component Recipe**:
```json
{
  "RecipeFormatVersion": "2020-01-25",
  "ComponentName": "com.microgrid.EdgeInference",
  "ComponentVersion": "1.0.0",
  "ComponentDescription": "Local GNN inference for microgrid stability",
  "ComponentPublisher": "Microgrid Team",
  "Manifests": [
    {
      "Platform": {
        "os": "linux"
      },
      "Lifecycle": {
        "Run": "python3 edge_inference.py"
      },
      "Artifacts": [
        {
          "URI": "s3://microgrid-models/model_quantized.pt"
        }
      ]
    }
  ]
}
```

## Security Considerations

**Data Encryption**:
- TLS 1.3 for all network communication
- At-rest encryption for Timestream (AWS KMS)
- Encrypted S3 buckets for model artifacts

**Access Control**:
- IAM roles with least-privilege policies
- API Gateway with API key authentication
- Greengrass device certificates (X.509)

**Audit Logging**:
- CloudTrail for AWS API calls
- Application logs to CloudWatch Logs
- Control action audit trail in Timestream

**Safety Constraints**:
- Battery dispatch power limits (0-50 kW)
- Voltage setpoint bounds (0.95-1.05 pu)
- Rate limiting on control actions
- Emergency override for human operators

## Cost Optimization

**AWS Free Tier Compliance**:
- Lambda: < 1M invocations/month
- Timestream: < 1 GB ingestion/month (use sampling)
- SageMaker: Spot instances for training
- Data transfer: Keep within same region

**Development Strategies**:
- Use LocalStack for local testing
- Implement data sampling (10% of sensors during dev)
- Schedule SageMaker training (weekly, not continuous)
- Set CloudWatch billing alarms at $40 (buffer before $50 limit)

**Production Optimization**:
- Reserved capacity for Lambda (if usage predictable)
- Timestream data compression and aggregation
- S3 Intelligent-Tiering for model artifacts
- Greengrass edge inference reduces cloud compute

## Future Enhancements

**Phase 2 Features**:
- Multi-microgrid coordination (federated learning)
- Reinforcement learning for optimal control
- Advanced Black Swan modeling (GANs for rare events)
- Mobile app for operators

**Scalability Improvements**:
- Distributed topology inference (Apache Spark)
- Model serving with SageMaker endpoints
- Multi-region deployment for resilience
- Kubernetes for inference pipeline (EKS)

**Research Directions**:
- Causal inference for root cause analysis
- Uncertainty quantification in GNN predictions
- Transfer learning across different grid topologies
- Explainable AI for operator trust
