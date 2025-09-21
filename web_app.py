#!/usr/bin/env python3
"""
Web UI for Universal AI Data Visualization Chatbot
FastAPI backend with WebSocket support for real-time progress updates
"""

import os
import json
import asyncio
from typing import Dict, List, Optional
from pathlib import Path
import pandas as pd
from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from rich.console import Console
from rich.text import Text
from rich.panel import Panel

from data_processor import DataProcessor
from smart_viz_generator import SmartVizGenerator
from simple_viz_engine import SimpleVizEngine
from summary_generator import PrivacySummaryGenerator
from query_processor import QueryProcessor

# Load environment variables
load_dotenv()


class WebSmartVizGenerator(SmartVizGenerator):
    """Web-compatible version of SmartVizGenerator with WebSocket progress updates"""
    
    def __init__(self, openai_api_key: str, websocket: WebSocket = None):
        super().__init__(openai_api_key)
        self.websocket = websocket
        
    async def send_progress(self, message: str, step: str = "processing"):
        """Send progress update via WebSocket"""
        if self.websocket:
            try:
                await self.websocket.send_json({
                    "type": "progress",
                    "step": step,
                    "message": message
                })
            except Exception:
                pass  # WebSocket might be closed
    
    async def chat_async(self, query: str, df: pd.DataFrame) -> Dict:
        """Optimized async version with comprehensive error handling"""

        await self.send_progress("🧠 Analyzing your query...", "analyzing")

        try:
            # Quick preprocessing for performance
            await self.send_progress("⚡ Optimizing data...", "preprocessing")

            # Sample large datasets for performance
            working_df = df
            if len(df) > 50000:
                working_df = df.sample(n=50000, random_state=42)
                await self.send_progress(f"📊 Sampled {len(working_df):,} rows for performance", "sampling")

            # Check if this is a count-only query first
            if self._is_count_only_query(query):
                await self.send_progress("🔢 Processing count query...", "counting")
                # Use full dataset (df) for accurate counts, not the performance sample (working_df)
                count_result = self._answer_count_query(query, df)
                await self.send_progress("✅ Count complete!", "complete")

                return {
                    "type": "count",
                    "file_path": None,
                    "summary": count_result,
                    "message": count_result
                }

            # Fast query analysis with fallback
            try:
                query_processor = QueryProcessor(working_df)
                intent = query_processor.parse_query(query)
                viz_type = query_processor.build_viz_type(intent)
                await self.send_progress(f"🎯 Query understood: {viz_type['type']}", "detected")
            except Exception as e:
                # Fallback to AI analysis
                await self.send_progress("🤖 Using AI analysis...", "fallback")
                viz_type = self._analyze_visualization_request(query, working_df)

            # Generate visualization with error handling
            try:
                if viz_type['type'] == 'map':
                    await self.send_progress("🗺️ Generating interactive map...", "generating_map")
                    result = await self._generate_interactive_map_async(query, working_df, viz_type)
                elif viz_type['type'] in ['bar_chart', 'line_chart', 'scatter_plot', 'pie_chart', 'histogram']:
                    await self.send_progress(f"📊 Creating {viz_type['type'].replace('_', ' ')}...", "generating_chart")
                    result = await self._generate_chart_async(query, working_df, viz_type)
                elif viz_type['type'] == 'table':
                    await self.send_progress("📋 Generating table...", "generating_table")
                    result = await self._generate_table_async(query, working_df, viz_type)
                else:
                    # Fallback to simple bar chart
                    await self.send_progress("📊 Creating fallback visualization...", "generating_chart")
                    result = await self._generate_simple_fallback(query, working_df)

                await self.send_progress("✅ Visualization complete!", "complete")
                return result

            except Exception as viz_error:
                # Final fallback
                await self.send_progress("🔄 Trying fallback method...", "fallback")
                return await self._generate_simple_fallback(query, working_df)

        except Exception as e:
            error_msg = f"Error generating visualization: {str(e)}"
            await self.send_progress(f"❌ {error_msg}", "error")
            return {
                "error": error_msg,
                "file_path": None,
                "summary": "Unable to generate visualization. Please try a simpler query or check your data format.",
                "type": "error"
            }

    async def _generate_simple_fallback(self, query: str, df: pd.DataFrame) -> Dict:
        """Generate a simple fallback visualization when AI fails"""
        try:
            # Create a basic summary table
            summary_generator = PrivacySummaryGenerator()

            # Simple column analysis
            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

            if numeric_cols and categorical_cols:
                # Create simple grouped summary
                group_col = categorical_cols[0]
                value_col = numeric_cols[0]

                try:
                    summary_data = df.groupby(group_col)[value_col].agg(['count', 'mean']).head(10)
                    table_html = summary_data.to_html(classes='table table-striped')

                    viz_type = {'type': 'table', 'target_columns': [value_col], 'group_by': [group_col]}
                    stats = {'total_records': len(df)}
                    summary = summary_generator.generate_summary(query, viz_type, stats)

                    return {
                        "type": "table",
                        "file_path": None,
                        "summary": summary,
                        "message": "Generated fallback table visualization",
                        "table_data": table_html
                    }
                except:
                    pass

            # Ultimate fallback - show basic data info
            info_html = f"""
            <div class="fallback-info">
                <h4>Data Overview</h4>
                <p><strong>Total Records:</strong> {len(df):,}</p>
                <p><strong>Columns:</strong> {len(df.columns)}</p>
                <p><strong>Numeric Columns:</strong> {len(numeric_cols)}</p>
                <p><strong>Categorical Columns:</strong> {len(categorical_cols)}</p>
            </div>
            """

            return {
                "type": "info",
                "file_path": None,
                "summary": f"📊 Data Insights: Dataset contains {len(df):,} records with {len(df.columns)} columns. Unable to create specific visualization, but data structure is available for analysis.",
                "message": "Showing basic data information",
                "table_data": info_html
            }

        except Exception as e:
            return {
                "type": "error",
                "file_path": None,
                "summary": "Unable to process data. Please check your dataset format.",
                "message": f"Fallback error: {str(e)}"
            }
    
    async def _generate_chart_async(self, query: str, df: pd.DataFrame, viz_type: Dict) -> Dict:
        """Async version of chart generation"""
        
        await self.send_progress("🎯 AI is generating chart name...", "generating_name")
        await self.send_progress("🤖 AI is writing visualization code...", "ai_coding")
        
        # Use the existing sync method but with progress updates
        result_path = self._generate_chart(query, df, viz_type, console=None)
        
        await self.send_progress("📊 Analyzing data for insights...", "analyzing_data")
        
        # Extract file path from result
        file_path = None
        if "successfully created and saved as:" in result_path:
            file_path = result_path.split("successfully created and saved as: ")[-1].strip()
        
        # Extract chart statistics for summary generation
        chart_stats = self._extract_chart_data(df, viz_type, None, None, None)
        
        # Generate summary with vision-based approach
        summary = self._generate_data_summary(query, df, viz_type, chart_stats, console=None, filepath=file_path)
        
        return {
            "type": "chart",
            "file_path": file_path,
            "summary": str(summary) if summary else None,
            "message": result_path
        }
    
    async def _generate_interactive_map_async(self, query: str, df: pd.DataFrame, viz_type: Dict) -> Dict:
        """Async version of map generation"""
        
        await self.send_progress("🎯 AI is generating map name...", "generating_name")
        await self.send_progress("🤖 AI is creating map code...", "ai_coding")
        
        # Use the existing sync method but with progress updates  
        result_path = self._generate_interactive_map(query, df, viz_type, console=None)
        
        await self.send_progress("🗺️ Analyzing geographic data...", "analyzing_data")
        
        # Extract file path from result
        file_path = None
        if "successfully created and saved as:" in result_path:
            file_path = result_path.split("successfully created and saved as: ")[-1].strip()
        
        # Extract chart statistics for summary generation
        chart_stats = self._extract_chart_data(df, viz_type, None, None, None)
        
        # Generate summary (maps don't support vision-based analysis, so filepath=None)
        summary = self._generate_data_summary(query, df, viz_type, chart_stats, console=None, filepath=None)
            
        return {
            "type": "map",
            "file_path": file_path,
            "summary": str(summary) if summary else None,
            "message": result_path
        }
    
    async def _generate_table_async(self, query: str, df: pd.DataFrame, viz_type: Dict) -> Dict:
        """Async version of table generation - adaptive to any dataset"""

        await self.send_progress("📋 Formatting table display...", "formatting")

        try:
            # Get column information for adaptive table generation
            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            all_cols = df.columns.tolist()

            # Determine what type of table to show based on query and data
            table_data = None
            table_title = "Data Table"

            # Check if query mentions specific columns or aggregations
            query_lower = query.lower()

            # Look for grouping/aggregation requests
            if any(word in query_lower for word in ['by', 'group', 'per', 'each']) and categorical_cols and numeric_cols:
                # Find the best categorical column for grouping
                group_col = None
                for col in categorical_cols:
                    if col.lower() in query_lower or any(word in col.lower() for word in query_lower.split()):
                        group_col = col
                        break

                if not group_col and categorical_cols:
                    group_col = categorical_cols[0]  # Use first categorical column

                # Find the best numeric column for aggregation
                value_col = None
                if numeric_cols:
                    for col in numeric_cols:
                        if col.lower() in query_lower or any(word in col.lower() for word in query_lower.split()):
                            value_col = col
                            break
                    if not value_col:
                        value_col = numeric_cols[0]  # Use first numeric column

                if group_col and value_col:
                    # Create grouped summary
                    table_data = df.groupby(group_col)[value_col].agg(['count', 'mean', 'sum']).round(2).head(15)
                    table_data.columns = ['Count', 'Average', 'Total']
                    table_title = f"{value_col} by {group_col}"

            # Look for summary/statistics requests
            elif any(word in query_lower for word in ['summary', 'stats', 'statistics', 'overview']) and numeric_cols:
                # Show summary statistics for numeric columns
                table_data = df[numeric_cols].describe().round(2).T
                table_title = "Summary Statistics"

            # Look for top/bottom requests
            elif any(word in query_lower for word in ['top', 'bottom', 'highest', 'lowest', 'best', 'worst']) and numeric_cols:
                # Find the column to sort by
                sort_col = numeric_cols[0]  # Default to first numeric
                for col in numeric_cols:
                    if col.lower() in query_lower:
                        sort_col = col
                        break

                ascending = any(word in query_lower for word in ['bottom', 'lowest', 'worst'])

                # Show top/bottom records
                limit = 10
                # Extract number if specified (e.g., "top 5", "bottom 20")
                import re
                numbers = re.findall(r'\b(\d+)\b', query_lower)
                if numbers:
                    limit = min(int(numbers[0]), 50)  # Cap at 50 rows

                table_data = df.nlargest(limit, sort_col) if not ascending else df.nsmallest(limit, sort_col)
                direction = "Bottom" if ascending else "Top"
                table_title = f"{direction} {limit} by {sort_col}"

            # Default: show sample of data with smart column selection
            if table_data is None:
                # Select the most relevant columns (limit to 6 for readability)
                display_cols = []

                # Always include name/title columns if available
                name_cols = [col for col in all_cols if any(word in col.lower() for word in ['name', 'title', 'school', 'company'])]
                display_cols.extend(name_cols[:2])

                # Add some numeric columns
                display_cols.extend(numeric_cols[:3])

                # Add a categorical column if space
                if len(display_cols) < 5 and categorical_cols:
                    cat_col = [col for col in categorical_cols if col not in display_cols][0] if categorical_cols else None
                    if cat_col:
                        display_cols.append(cat_col)

                # Fallback: use first 5 columns
                if not display_cols:
                    display_cols = all_cols[:5]

                # Ensure we don't exceed available columns
                display_cols = [col for col in display_cols if col in df.columns][:6]

                table_data = df[display_cols].head(20)
                table_title = f"Sample Data ({len(table_data)} rows)"

            # Convert to HTML with enhanced styling
            if table_data is not None:
                table_html = table_data.to_html(
                    classes='table table-striped table-bordered table-hover custom-data-table',
                    table_id='data-table',
                    escape=False,
                    border=0
                )

                # Enhanced styling with custom CSS
                enhanced_css = """
                <style>
                .table-container {
                    margin: 20px 0;
                    padding: 20px;
                    background: #f8f9fa;
                    border-radius: 8px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }
                .table-title {
                    color: #2c3e50;
                    font-weight: 600;
                    margin-bottom: 15px;
                    font-size: 1.2rem;
                    border-bottom: 2px solid #3498db;
                    padding-bottom: 8px;
                }
                .custom-data-table {
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    font-size: 0.9rem;
                    margin: 0 auto;
                    background: white;
                    border-radius: 6px;
                    overflow: hidden;
                }
                .custom-data-table th {
                    background-color: #34495e;
                    color: white;
                    font-weight: 600;
                    text-align: center;
                    padding: 12px 15px;
                    border: none;
                    font-size: 0.85rem;
                    text-transform: uppercase;
                    letter-spacing: 0.5px;
                }
                .custom-data-table td {
                    padding: 10px 15px;
                    text-align: center;
                    border-left: 1px solid #e9ecef;
                    border-right: 1px solid #e9ecef;
                    vertical-align: middle;
                }
                .custom-data-table tbody tr:nth-child(even) {
                    background-color: #f8f9fa;
                }
                .custom-data-table tbody tr:hover {
                    background-color: #e3f2fd;
                    transition: background-color 0.2s ease;
                }
                .custom-data-table tbody tr:first-child td {
                    border-top: 2px solid #3498db;
                }
                .custom-data-table tbody tr:last-child td {
                    border-bottom: 2px solid #3498db;
                }
                /* Responsive design for smaller screens */
                @media (max-width: 768px) {
                    .custom-data-table {
                        font-size: 0.8rem;
                    }
                    .custom-data-table th,
                    .custom-data-table td {
                        padding: 8px 10px;
                    }
                }
                /* Number formatting for better readability */
                .custom-data-table td:has(> [data-type="number"]),
                .custom-data-table td:last-child {
                    font-weight: 500;
                    color: #2c3e50;
                }
                </style>
                """

                # Add container and enhanced styling
                table_output = f"""
                {enhanced_css}
                <div class="table-container">
                    <h4 class="table-title">{table_title}</h4>
                    {table_html}
                </div>
                """
            else:
                table_output = "<p>No data available to display.</p>"

            # Generate privacy-preserving table summary using PrivacySummaryGenerator
            from summary_generator import PrivacySummaryGenerator
            summary_generator = PrivacySummaryGenerator()

            # Collect table metadata for better summaries (no raw data exposed)
            table_stats = {
                'total_records': len(df),
                'table_type': table_title,
                'categories_count': len(table_data) if hasattr(table_data, '__len__') else 'multiple'
            }

            # Add table-specific information to viz_type for context
            enhanced_viz_type = viz_type.copy()
            enhanced_viz_type['type'] = 'table'
            if not enhanced_viz_type.get('target_columns') and table_data is not None:
                # Extract target columns from the actual table data
                if hasattr(table_data, 'columns'):
                    enhanced_viz_type['target_columns'] = [table_data.columns[0]] if len(table_data.columns) > 0 else []

            # Generate context-aware summary
            summary = summary_generator.generate_summary(query, enhanced_viz_type, table_stats)

            return {
                "type": "table",
                "file_path": None,
                "summary": str(summary) if summary else None,
                "message": "Table generated successfully",
                "table_data": table_output
            }

        except Exception as e:
            # Fallback: simple table with first few columns and rows
            try:
                simple_cols = df.columns[:5].tolist()
                simple_data = df[simple_cols].head(10)
                fallback_html = simple_data.to_html(classes='table table-striped', escape=False, index=False)

                return {
                    "type": "table",
                    "file_path": None,
                    "summary": "Basic data table view",
                    "message": "Table generated successfully (simplified view)",
                    "table_data": fallback_html
                }
            except:
                return {
                    "type": "table",
                    "file_path": None,
                    "summary": None,
                    "message": f"Error generating table: {str(e)}",
                    "table_data": None
                }


class ConnectionManager:
    """Manages WebSocket connections"""
    
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)


# Dataset persistence configuration
PERSISTENT_DATASET_PATH = "current_dataset.csv"
DATASET_INFO_PATH = "dataset_info.json"


def save_dataset_info(filename: str, original_name: str, shape: tuple, source: str = "upload"):
    """Save dataset metadata for persistence"""
    info = {
        "filename": filename,
        "original_name": original_name,
        "upload_date": datetime.now().isoformat(),
        "shape": shape,
        "source": source  # "upload" or "default"
    }
    
    try:
        with open(DATASET_INFO_PATH, 'w') as f:
            json.dump(info, f, indent=2)
    except Exception as e:
        print(f"Warning: Could not save dataset info: {e}")


def load_dataset_info() -> Optional[Dict]:
    """Load dataset metadata"""
    try:
        if os.path.exists(DATASET_INFO_PATH):
            with open(DATASET_INFO_PATH, 'r') as f:
                return json.load(f)
    except Exception as e:
        print(f"Warning: Could not load dataset info: {e}")
    return None


def load_persistent_dataset() -> tuple[Optional[pd.DataFrame], Optional[DataProcessor]]:
    """Load persistent dataset if available"""
    
    # Try to load persistent dataset first
    if os.path.exists(PERSISTENT_DATASET_PATH):
        try:
            print(f"🔄 Loading persistent dataset from {PERSISTENT_DATASET_PATH}...")
            data_processor = DataProcessor(PERSISTENT_DATASET_PATH)
            df = data_processor.df
            print(f"✅ Loaded persistent dataset: {len(df):,} rows")
            return df, data_processor
        except Exception as e:
            print(f"⚠️ Could not load persistent dataset: {e}")
            # Clean up corrupted persistent files
            try:
                os.remove(PERSISTENT_DATASET_PATH)
                if os.path.exists(DATASET_INFO_PATH):
                    os.remove(DATASET_INFO_PATH)
            except:
                pass
    
    # Fallback to default dataset
    if os.path.exists("Data.csv"):
        try:
            print("🔄 Loading default dataset (Data.csv)...")
            data_processor = DataProcessor("Data.csv")
            df = data_processor.df
            print(f"✅ Loaded default dataset: {len(df):,} rows")
            
            # Save default dataset info
            save_dataset_info("Data.csv", "Data.csv", df.shape, "default")
            
            return df, data_processor
        except Exception as e:
            print(f"⚠️ Could not load default dataset: {e}")
    
    return None, None


# Global variables
app = FastAPI(title="Universal AI Data Visualization Chatbot", version="1.0.0")
manager = ConnectionManager()
current_df: Optional[pd.DataFrame] = None
data_processor: Optional[DataProcessor] = None

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
app.mount("/static", StaticFiles(directory="static", html=True), name="static")
app.mount("/visualizations", StaticFiles(directory="visualizations"), name="visualizations")


@app.get("/map/{filename}")
async def serve_map(filename: str):
    """Serve map files with proper headers for iframe display"""
    map_path = f"visualizations/maps/{filename}"
    
    if not os.path.exists(map_path):
        raise HTTPException(status_code=404, detail="Map not found")
    
    return FileResponse(
        map_path, 
        media_type="text/html",
        headers={
            "Content-Security-Policy": "default-src 'self' 'unsafe-inline' 'unsafe-eval' https: data: blob:;",
            "X-Frame-Options": "SAMEORIGIN"
        }
    )


@app.get("/", response_class=HTMLResponse)
async def get_index():
    """Serve the main web interface"""
    return FileResponse("static/index.html")


@app.post("/upload-csv/")
async def upload_csv(file: UploadFile = File(...)):
    """Upload and process CSV file with persistence"""
    global current_df, data_processor
    
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV")
    
    try:
        # Save uploaded file content directly as persistent dataset
        with open(PERSISTENT_DATASET_PATH, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Process the CSV from persistent location
        data_processor = DataProcessor(PERSISTENT_DATASET_PATH)
        current_df = data_processor.df
        
        # Save dataset metadata
        save_dataset_info(
            filename=PERSISTENT_DATASET_PATH,
            original_name=file.filename,
            shape=current_df.shape,
            source="upload"
        )
        
        return {
            "status": "success",
            "message": f"Loaded {len(current_df):,} rows with {len(current_df.columns)} columns",
            "shape": current_df.shape,
            "columns": list(current_df.columns)[:10],  # First 10 columns
            "source": "upload",
            "original_filename": file.filename
        }
        
    except Exception as e:
        # Clean up on error
        try:
            if os.path.exists(PERSISTENT_DATASET_PATH):
                os.remove(PERSISTENT_DATASET_PATH)
            if os.path.exists(DATASET_INFO_PATH):
                os.remove(DATASET_INFO_PATH)
        except:
            pass
        raise HTTPException(status_code=400, detail=f"Error processing CSV: {str(e)}")


# Removed redundant function - now using optimized QueryProcessor approach


@app.get("/dataset-info/")
async def get_dataset_info():
    """Get information about the currently loaded dataset"""
    global current_df

    if current_df is None:
        return {"status": "no_data", "message": "No dataset loaded"}

    # Load dataset metadata
    dataset_info = load_dataset_info()

    base_info = {
        "status": "loaded",
        "shape": current_df.shape,
        "columns": list(current_df.columns),
        "numeric_columns": current_df.select_dtypes(include=['number']).columns.tolist(),
        "date_columns": current_df.select_dtypes(include=['datetime']).columns.tolist(),
        "memory_usage": f"{current_df.memory_usage().sum() / 1024 / 1024:.1f} MB"
    }

    # Add persistence information if available
    if dataset_info:
        base_info.update({
            "source": dataset_info.get("source", "unknown"),
            "original_filename": dataset_info.get("original_name", "unknown"),
            "upload_date": dataset_info.get("upload_date", "unknown"),
            "is_persistent": True
        })
    else:
        base_info.update({
            "source": "unknown",
            "is_persistent": False
        })

    return base_info


@app.get("/example-queries/")
async def get_example_queries():
    """Get optimized example queries based on dataset structure"""
    global current_df

    if current_df is None:
        return {"status": "no_data", "queries": []}

    try:
        # Load dataset metadata
        dataset_info = load_dataset_info()
        filename = dataset_info.get("original_name", "data.csv") if dataset_info else "data.csv"

        # Use query processor to generate intelligent examples
        query_processor = QueryProcessor(current_df)

        # Generate smart example queries based on data structure
        numeric_cols = current_df.select_dtypes(include=['number']).columns.tolist()
        categorical_cols = current_df.select_dtypes(include=['object', 'category']).columns.tolist()
        date_cols = current_df.select_dtypes(include=['datetime']).columns.tolist()

        queries = []

        # Generate contextual queries based on filename and columns
        if any(word in filename.lower() for word in ['sales', 'revenue', 'financial']):
            if numeric_cols and categorical_cols:
                queries.extend([
                    f"Show me a bar chart of {numeric_cols[0]} by {categorical_cols[0]}",
                    f"Create a pie chart showing {categorical_cols[0]} distribution",
                    f"Display top 10 {categorical_cols[0]} by {numeric_cols[0]}"
                ])

        elif any(word in filename.lower() for word in ['school', 'student', 'education', 'sat']):
            if numeric_cols:
                queries.extend([
                    f"Compare average {numeric_cols[0]} across categories",
                    f"Show me the distribution of {numeric_cols[0]}",
                    f"Create a bar chart ranking by {numeric_cols[0]}"
                ])

        elif any(word in filename.lower() for word in ['crash', 'accident', 'traffic']):
            if categorical_cols:
                queries.extend([
                    f"Show crashes by {categorical_cols[0]}",
                    f"Generate a map of accident locations",
                    f"Display crash trends over time"
                ])

        # Generic smart queries if not enough specific ones
        if len(queries) < 3:
            if numeric_cols and categorical_cols:
                queries.extend([
                    f"Show {numeric_cols[0]} by {categorical_cols[0]}",
                    f"Create a chart comparing {categorical_cols[0]} values"
                ])

            if date_cols and numeric_cols:
                queries.append(f"Show trends of {numeric_cols[0]} over time")

            # Always include a table option
            queries.append("Show me the first 10 rows of data")

        # Ensure we have 4 queries
        if len(queries) < 4:
            queries.append("Display basic data statistics")

        return {
            "status": "success",
            "queries": queries[:4],
            "filename": filename
        }

    except Exception as e:
        # Fallback to simple queries
        return {
            "status": "success",
            "queries": [
                "Show me a bar chart of the data",
                "Create a summary table",
                "Display data distribution",
                "Show the first 10 rows"
            ],
            "filename": filename if 'filename' in locals() else "data.csv"
        }


@app.post("/clear-dataset/")
async def clear_dataset():
    """Clear persistent dataset and revert to default"""
    global current_df, data_processor
    
    try:
        # Remove persistent files
        if os.path.exists(PERSISTENT_DATASET_PATH):
            os.remove(PERSISTENT_DATASET_PATH)
        if os.path.exists(DATASET_INFO_PATH):
            os.remove(DATASET_INFO_PATH)
        
        # Reload default dataset
        current_df, data_processor = load_persistent_dataset()
        
        if current_df is not None:
            return {
                "status": "success",
                "message": f"Reverted to default dataset: {len(current_df):,} rows",
                "shape": current_df.shape
            }
        else:
            return {
                "status": "success", 
                "message": "Dataset cleared - no default available"
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing dataset: {str(e)}")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time communication"""
    await manager.connect(websocket)
    
    try:
        while True:
            # Receive query from client
            data = await websocket.receive_json()
            query = data.get("query", "")
            
            if not query:
                await websocket.send_json({
                    "type": "error",
                    "message": "No query provided"
                })
                continue
            
            if current_df is None:
                await websocket.send_json({
                    "type": "error", 
                    "message": "No dataset loaded. Please upload a CSV file first."
                })
                continue
            
            # Get OpenAI API key
            openai_api_key = os.getenv("OPENAI_API_KEY")
            if not openai_api_key:
                await websocket.send_json({
                    "type": "error",
                    "message": "OpenAI API key not configured"
                })
                continue
            
            # Create web-compatible generator
            generator = WebSmartVizGenerator(openai_api_key, websocket)
            
            # Process the query
            result = await generator.chat_async(query, current_df)
            
            # Send final result
            await websocket.send_json({
                "type": "result",
                "data": result
            })
            
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        try:
            await websocket.send_json({
                "type": "error",
                "message": f"Unexpected error: {str(e)}"
            })
        except:
            pass
        manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    
    # Create static directory if it doesn't exist
    os.makedirs("static", exist_ok=True)
    
    # Load persistent or default dataset
    current_df, data_processor = load_persistent_dataset()
    
    if current_df is not None:
        dataset_info = load_dataset_info()
        if dataset_info:
            source = dataset_info.get("source", "unknown")
            original_name = dataset_info.get("original_name", "unknown")
            print(f"📊 Dataset ready: {source} ({original_name})")
    else:
        print("⚠️ No dataset available")
    
    print("🚀 Starting web server...")
    print("📱 Open your browser to: http://localhost:9000")
    
    uvicorn.run(app, host="0.0.0.0", port=9000, log_level="info")