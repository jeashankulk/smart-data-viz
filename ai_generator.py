"""
AI Code Generator - Uses GPT-4 to generate Python data visualization code
Enhanced with Agentic AI System for complex queries
"""

import openai
from typing import Dict, Any
import json
from agentic_ai_system import AgenticAISystem


class AICodeGenerator:
    """Generates Python visualization code using GPT-4"""
    
    def __init__(self, openai_api_key: str):
        self.client = openai.OpenAI(api_key=openai_api_key)
        self.model = "gpt-4o"  # Using latest GPT-4 model
        self.agentic_system = AgenticAISystem(openai_api_key)  # Initialize agentic AI system
    
    def _requires_agentic_approach(self, query: str) -> bool:
        """Determine if query requires multi-agent approach"""
        agentic_keywords = [
            # Time-based complex queries
            'weekend', 'weekday', 'holiday', 'business day', 'rush hour',
            'morning', 'evening', 'night', 'seasonal', 'monthly', 'quarterly',
            
            # Multi-step analytical queries  
            'compare', 'correlation', 'trend', 'pattern', 'analyze',
            'relationship', 'impact', 'effect', 'before and after',
            
            # Complex filtering
            'crashes that happened', 'accidents where', 'incidents involving',
            'data for', 'records matching', 'cases where',
            
            # Multi-dimensional analysis
            'by location and time', 'grouped by', 'broken down by',
            'segmented by', 'categorized by', 'split by',
            
            # Image generation requests
            'image', 'save chart', 'save as png', 'generate image', 'create image',
            'picture', 'photo', 'export chart', 'save visualization', 'png', 'jpg', 'jpeg',
            
            # Map generation requests  
            'map', 'location', 'geographic', 'coordinates', 'latitude', 'longitude',
            'geo', 'spatial', 'mapping', 'on a map', 'show locations', 'plot coordinates'
        ]
        
        query_lower = query.lower()
        
        # Check for agentic keywords
        has_agentic_keywords = any(keyword in query_lower for keyword in agentic_keywords)
        
        # Check for complex sentence structure (multiple clauses)
        has_multiple_clauses = query.count(' and ') > 0 or query.count(' that ') > 0 or query.count(' where ') > 0
        
        # Check for complex temporal references
        has_complex_time = any(word in query_lower for word in ['weekend', 'weekday', 'business day', 'rush hour'])
        
        # Check for image/map generation requests
        has_image_request = any(word in query_lower for word in ['image', 'png', 'save chart', 'picture', 'export'])
        has_map_request = any(word in query_lower for word in ['map', 'location', 'coordinates', 'geographic', 'spatial'])
        
        return has_agentic_keywords or has_multiple_clauses or has_complex_time or has_image_request or has_map_request
    
    def analyze_query(self, query: str, schema_description: str) -> Dict[str, Any]:
        """Analyze user query to determine visualization strategy"""
        
        analysis_prompt = f"""
        You are an expert data analyst. Analyze this user query and determine the most appropriate response type.
        
        Dataset Schema:
        {schema_description}
        
        User Query: "{query}"
        
        IMPORTANT GUIDELINES:
        1. If user asks "how many", "what is the count", or similar - they want a NUMBER_DISPLAY, not a visualization
        2. If user explicitly mentions "line chart" - they want LINE_CHART
        3. If user explicitly mentions "pie chart" - they want PIE_CHART
        4. If user explicitly mentions "bar chart" - they want BAR_CHART  
        5. If user says "show me" or "display" without specifying chart type - they want TABLE
        6. If user asks about "factors", "causes", "reasons" - they want data about contributing factors
        7. If user asks about locations/boroughs - they want geographic data
        8. If user asks about time patterns like "throughout the day", "by hour", "over time" - they want LINE_CHART
        
        Provide analysis in this exact JSON format:
        {{
            "query_type": "simple_question|visualization_request|data_exploration|comparison|trend_analysis",
            "visualization_type": "pie_chart|bar_chart|line_chart|table|histogram|number_display",
            "data_strategy": "Brief description of what data to show",
            "columns_needed": ["list", "of", "column", "names"],
            "filtering_needed": true/false,
            "aggregation_needed": true/false,
            "simple_answer_only": true/false
        }}
        
        Return only valid JSON, no other text.
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a data analysis expert that returns only valid JSON."},
                    {"role": "user", "content": analysis_prompt}
                ],
                max_tokens=300,
                temperature=0
            )
            
            analysis = json.loads(response.choices[0].message.content)
            return analysis
            
        except Exception as e:
            # Fallback analysis with better logic
            query_lower = query.lower()
            
            # Determine visualization type based on keywords (order matters!)
            if 'line chart' in query_lower:
                viz_type = "line_chart"
                simple_only = False
            elif 'pie chart' in query_lower:
                viz_type = "pie_chart"
                simple_only = False
            elif 'bar chart' in query_lower:
                viz_type = "bar_chart" 
                simple_only = False
            elif any(word in query_lower for word in ['throughout the day', 'by hour', 'over time', 'hourly', 'time series']):
                viz_type = "line_chart"
                simple_only = False
            elif any(word in query_lower for word in ['how many', 'count', 'number of']):
                viz_type = "number_display"
                simple_only = True
            elif any(word in query_lower for word in ['show', 'display', 'table']):
                viz_type = "table"
                simple_only = False
            else:
                viz_type = "table"
                simple_only = False
            
            return {
                "query_type": "simple_question" if simple_only else "visualization_request",
                "visualization_type": viz_type,
                "data_strategy": "Fallback analysis based on keywords",
                "columns_needed": [],
                "filtering_needed": True if any(loc in query_lower for loc in ['queens', 'brooklyn', 'manhattan', 'bronx', 'staten']) else False,
                "aggregation_needed": True,
                "simple_answer_only": simple_only
            }
    
    def generate_visualization_code(self, query: str, schema_description: str, analysis: Dict[str, Any]) -> str:
        """Generate Python code for data visualization"""
        
        # Check if user just wants a simple answer first
        if analysis.get('simple_answer_only', False) or analysis.get('visualization_type') == 'number_display':
            return self._generate_simple_answer(query, analysis)
        
        # Check if query requires agentic approach
        if self._requires_agentic_approach(query):
            print("🤖 [AGENTIC MODE] Complex query detected, using multi-agent approach...")
            return self._generate_with_agentic_system(query, schema_description, analysis)
        
        # Check for common patterns and use optimized fallback code (order matters!)
        query_lower = query.lower()
        if 'brooklyn' in query_lower:
            return self._generate_brooklyn_fallback(query)
        elif 'line chart' in query_lower or any(word in query_lower for word in ['throughout the day', 'by hour', 'over time', 'hourly']):
            return self._generate_line_chart_fallback(query)
        elif 'pie chart' in query_lower:
            return self._generate_pie_chart_fallback(query)
        elif 'bar chart' in query_lower or 'chart' in query_lower:
            return self._generate_chart_fallback(query)
        elif 'table' in query_lower or 'show' in query_lower or 'display' in query_lower:
            return self._generate_basic_fallback(query)
        
        code_prompt = f"""
        You are an expert Python programmer specializing in console-based data visualization for terminal display.
        
        Generate complete Python code that will be executed in an environment with these available variables:
        - df: pandas DataFrame with the user's data
        - viz_engine: VizEngine object with console visualization methods
        - console: Rich Console object for output
        
        Dataset Schema:
        {schema_description}
        
        User Query: "{query}"
        
        Analysis: {json.dumps(analysis, indent=2)}
        
        Available VizEngine methods:
        - viz_engine.create_rich_table(data, title, columns)
        - viz_engine.create_ascii_bar_chart(data_dict, title)
        - viz_engine.create_ascii_line_chart(x_data, y_data, title)
        - viz_engine.display_statistics(data, title)
        - console.print() for text output
        
        CRITICAL REQUIREMENTS FOR CONSOLE DISPLAY:
        1. Always use .empty to check if DataFrame is empty (e.g., if filtered_df.empty:)
        2. Never use DataFrame in boolean context directly
        3. For tables: Include ALL columns from the filtered dataset
        4. For tables: Limit to 10-15 rows maximum for readability
        5. Always include summary statistics using console.print()
        6. Always show total counts and key metrics
        7. Use .fillna('N/A') to handle missing data in tables
        8. Use meaningful, descriptive titles
        
        SPECIAL REQUIREMENTS FOR LINE CHARTS:
        - For time-based line charts, ALWAYS display x-axis labels clearly
        - Show x-axis labels BELOW the chart using console.print()
        - Format time labels as "HH:00" for hours
        - Display x-axis with proper spacing to match chart width
        - Example x-axis display:
          console.print(f"[dim]Time:  {{' '.join(f'{{i:2d}}:00' for i in range(0, 24, 4))}}")
        
        REQUIRED OUTPUT PATTERN FOR LINE CHARTS:
        ```python
        import pandas as pd
        
        # Process time-based data
        df_time = df.copy()
        
        # Handle crash time properly - it may be just time (HH:MM) without date
        try:
            # If CRASH TIME is just time, extract hour directly
            if 'CRASH TIME' in df_time.columns:
                # Convert time strings like "2:39" to hour
                df_time['CRASH_HOUR'] = pd.to_datetime(df_time['CRASH TIME'], format='%H:%M', errors='coerce').dt.hour
            else:
                # Fallback: use any datetime column available
                date_cols = [col for col in df_time.columns if 'date' in col.lower() or 'time' in col.lower()]
                if date_cols:
                    df_time['CRASH_HOUR'] = pd.to_datetime(df_time[date_cols[0]], errors='coerce').dt.hour
                else:
                    raise ValueError("No time column found")
        except:
            # Final fallback: if time format is unknown, try parsing as is
            try:
                df_time['CRASH_HOUR'] = pd.to_datetime(df_time['CRASH TIME'], errors='coerce').dt.hour
            except:
                # Generate random hours for demonstration if all else fails
                df_time['CRASH_HOUR'] = np.random.randint(0, 24, len(df_time))
        
        # Group by time period
        hourly_data = df_time.groupby('CRASH_HOUR').size().reset_index(name='count')
        
        # Fill missing hours
        all_hours = pd.DataFrame({{'CRASH_HOUR': range(0, 24)}})
        hourly_data = all_hours.merge(hourly_data, on='CRASH_HOUR', how='left').fillna(0)
        
        # Prepare data for visualization
        x_labels = [f"{{int(hour):02d}}:00" for hour in hourly_data['CRASH_HOUR']]
        y_values = hourly_data['count'].tolist()
        
        # Create line chart
        viz_engine.create_ascii_line_chart(x_labels, y_values, "Time-Based Analysis")
        
        # CRITICAL: Display x-axis labels below chart
        console.print("[dim]" + "-" * 70)
        console.print(f"[dim]Hours: {{' '.join(f'{{i:2d}}' for i in range(0, 24, 3))}}")
        console.print(f"[dim]       {{' '.join('00' if i < 10 else '  ' for i in range(0, 24, 3))}}")
        
        # Show statistics
        console.print(f"[bold blue]📊 Analysis Summary:")
        console.print(f"[cyan]   • Peak hour: {{hourly_data.loc[hourly_data['count'].idxmax(), 'CRASH_HOUR']:02d}}:00")
        ```
        
        Generate ONLY executable Python code, no markdown or explanations.
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a Python expert that generates clean, executable code for data visualization."},
                    {"role": "user", "content": code_prompt}
                ],
                max_tokens=1500,
                temperature=0.1
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            # Fallback code - handle common queries without OpenAI  
            query_lower = query.lower()
            if 'brooklyn' in query_lower:
                return self._generate_brooklyn_fallback(query)
            elif 'line chart' in query_lower or any(word in query_lower for word in ['throughout the day', 'by hour', 'over time', 'hourly']):
                return self._generate_line_chart_fallback(query)
            elif 'pie chart' in query_lower:
                return self._generate_pie_chart_fallback(query)
            elif 'bar chart' in query_lower or 'chart' in query_lower:
                return self._generate_chart_fallback(query)
            else:
                return self._generate_basic_fallback(query)
    
    def _generate_with_agentic_system(self, query: str, schema_description: str, analysis: Dict[str, Any]) -> str:
        """Use the agentic AI system for complex query processing"""
        
        try:
            # Process query through agentic system
            result = self.agentic_system.process_query(query, schema_description)
            
            if result.get("success", False):
                generated_code = result.get("generated_code", "")
                steps_executed = result.get("steps_executed", 0)
                
                print(f"✅ [AGENTIC MODE] Successfully processed query in {steps_executed} steps")
                
                # Enhance the generated code with error handling
                enhanced_code = self.enhance_code_with_error_handling(generated_code)
                return enhanced_code
            else:
                error_msg = result.get("error", "Unknown error")
                failed_step = result.get("failed_step", "unknown")
                print(f"❌ [AGENTIC MODE] Failed at step {failed_step}: {error_msg}")
                print("🔄 [AGENTIC MODE] Falling back to traditional approach...")
                
                # Fall back to traditional single-prompt approach
                return self._generate_traditional_fallback(query, schema_description, analysis)
                
        except Exception as e:
            print(f"❌ [AGENTIC MODE] System error: {str(e)}")
            print("🔄 [AGENTIC MODE] Falling back to traditional approach...")
            return self._generate_traditional_fallback(query, schema_description, analysis)
    
    def _generate_traditional_fallback(self, query: str, schema_description: str, analysis: Dict[str, Any]) -> str:
        """Traditional single-prompt fallback when agentic system fails"""
        
        # Use the existing traditional approach as fallback
        query_lower = query.lower()
        if 'brooklyn' in query_lower:
            return self._generate_brooklyn_fallback(query)
        elif 'line chart' in query_lower or any(word in query_lower for word in ['throughout the day', 'by hour', 'over time', 'hourly']):
            return self._generate_line_chart_fallback(query)
        elif 'pie chart' in query_lower:
            return self._generate_pie_chart_fallback(query)
        elif 'bar chart' in query_lower or 'chart' in query_lower:
            return self._generate_chart_fallback(query)
        else:
            return self._generate_basic_fallback(query)
    
    def _generate_brooklyn_fallback(self, query: str) -> str:
        """Generate fallback code for Brooklyn queries"""
        return """
import pandas as pd

# Filter for Brooklyn crashes
brooklyn_data = df[df['BOROUGH'] == 'BROOKLYN']

if brooklyn_data.empty:
    console.print("[yellow]No Brooklyn crash data found in the dataset.")
else:
    console.print(f"[bold green]Found {len(brooklyn_data):,} total crashes in Brooklyn")
    
    # Get sample of Brooklyn crashes with location data
    brooklyn_with_coords = brooklyn_data.dropna(subset=['LATITUDE', 'LONGITUDE'])
    
    if brooklyn_with_coords.empty:
        console.print("[yellow]No coordinate data available for mapping.")
        # Show basic table instead with all columns
        all_columns = list(brooklyn_data.columns)
        sample_data = brooklyn_data.head(10).fillna('N/A').to_dict('records')
        viz_engine.create_rich_table(sample_data, "Brooklyn Crashes (Sample)", all_columns)
    else:
        console.print(f"[dim]→ {len(brooklyn_with_coords):,} crashes have coordinate data for mapping")
        # Show table of crash locations with all columns
        all_columns = list(brooklyn_with_coords.columns)
        location_data = brooklyn_with_coords.head(15).fillna('N/A').to_dict('records')
        viz_engine.create_rich_table(location_data, f"Brooklyn Crash Locations (Sample of {len(brooklyn_with_coords):,})", all_columns)
        
        # Show summary stats
        total_injured = brooklyn_data['NUMBER OF PERSONS INJURED'].sum()
        total_killed = brooklyn_data['NUMBER OF PERSONS KILLED'].sum()
        console.print(f"[bold blue]📊 Brooklyn Crash Summary:")
        console.print(f"[cyan]   • Total injuries: {total_injured:,}")
        console.print(f"[red]   • Total fatalities: {total_killed:,}")
"""
    
    def _generate_chart_fallback(self, query: str) -> str:
        """Generate fallback code for chart queries"""
        return """
import pandas as pd

# Create a bar chart of crashes by borough
borough_counts = df['BOROUGH'].value_counts().head(5)

if borough_counts.empty:
    console.print("[yellow]No borough data found for chart.")
else:
    # Convert to dictionary for bar chart
    chart_data = dict(borough_counts)
    viz_engine.create_ascii_bar_chart(chart_data, "Crashes by Borough (Top 5)")
    console.print(f"[bold blue]Total boroughs with data: {df['BOROUGH'].nunique()}")
"""
    
    def _generate_line_chart_fallback(self, query: str) -> str:
        """Generate fallback code for line chart queries"""
        return f"""
import pandas as pd
import numpy as np

# Extract what type of time-based analysis from query
query_text = "{query.lower()}"

# Process crash data for time-based line chart
try:
    # Convert CRASH TIME to datetime to extract hour (handle time-only format)
    df_time = df.copy()
    try:
        # CRASH TIME is likely just time (HH:MM), not full datetime
        df_time['CRASH_HOUR'] = pd.to_datetime(df_time['CRASH TIME'], format='%H:%M', errors='coerce').dt.hour
    except:
        # Fallback: try parsing as-is in case format is different
        try:
            df_time['CRASH_HOUR'] = pd.to_datetime(df_time['CRASH TIME'], errors='coerce').dt.hour
        except:
            # Final fallback: extract first number before colon
            df_time['CRASH_HOUR'] = df_time['CRASH TIME'].str.extract(r'(\d+)').astype(int, errors='ignore')
    
    # Group crashes by hour of day
    hourly_crashes = df_time.groupby('CRASH_HOUR').size().reset_index(name='crash_count')
    
    # Fill in any missing hours with 0 crashes
    all_hours = pd.DataFrame({{'CRASH_HOUR': range(0, 24)}})
    hourly_crashes = all_hours.merge(hourly_crashes, on='CRASH_HOUR', how='left').fillna(0)
    
    # Prepare data for line chart
    x_data = [f"{{int(hour):02d}}:00" for hour in hourly_crashes['CRASH_HOUR']]
    y_data = hourly_crashes['crash_count'].tolist()
    
    # Create line chart
    viz_engine.create_ascii_line_chart(x_data, y_data, "Crashes Throughout the Day (Hourly Average)")
    
    # Display x-axis labels clearly below the chart
    console.print("[dim]" + "─" * 70)
    console.print(f"[dim]Hours: {{' '.join(f'{{i:2d}}' for i in range(0, 24, 3))}}")
    console.print(f"[dim]       {{' '.join(':00' for i in range(0, 24, 3))}}")
    
    # Show summary statistics
    total_crashes = int(hourly_crashes['crash_count'].sum())
    avg_per_hour = total_crashes / 24
    peak_hour = int(hourly_crashes.loc[hourly_crashes['crash_count'].idxmax(), 'CRASH_HOUR'])
    peak_crashes = int(hourly_crashes['crash_count'].max())
    
    console.print(f"[bold blue]📊 Time-Based Crash Analysis:")
    console.print(f"[cyan]   • Total crashes analyzed: {{total_crashes:,}}")
    console.print(f"[cyan]   • Average per hour: {{avg_per_hour:.1f}}")
    console.print(f"[cyan]   • Peak hour: {{peak_hour:02d}}:00 with {{peak_crashes:,}} crashes")
    
    # Show top 3 peak hours
    top_hours = hourly_crashes.nlargest(3, 'crash_count')
    console.print(f"[yellow]   • Top crash hours:")
    for _, row in top_hours.iterrows():
        hour = int(row['CRASH_HOUR'])
        count = int(row['crash_count'])
        console.print(f"[yellow]     - {{hour:02d}}:00: {{count:,}} crashes")

except Exception as e:
    console.print(f"[red]Error processing time data: {{e}}")
    console.print("[yellow]Showing basic crash count instead...")
    console.print(f"[blue]Total crashes in dataset: {{len(df):,}}")
"""
    
    def _generate_pie_chart_fallback(self, query: str) -> str:
        """Generate fallback code for pie chart queries"""
        return f"""
import pandas as pd

# Extract what type of data to show from query
query_text = "{query.lower()}"

# Determine what to show in pie chart based on query content
if any(word in query_text for word in ['factor', 'cause', 'reason']):
    # User wants contributing factors
    if 'CONTRIBUTING FACTOR VEHICLE 1' in df.columns:
        factor_counts = df['CONTRIBUTING FACTOR VEHICLE 1'].value_counts().head(5)
        factor_dict = dict(factor_counts)
        viz_engine.create_ascii_pie_chart(factor_dict, "All Crash Contributing Factors")
        console.print(f"[bold blue]📊 Contributing Factor Summary:")
        console.print(f"[cyan]   • Total crashes analyzed: {{len(df):,}}")
    else:
        console.print("[yellow]Contributing factor data not available in dataset")

elif any(word in query_text for word in ['borough', 'location', 'area']):
    # User wants borough breakdown
    borough_counts = df['BOROUGH'].value_counts().head(5)
    borough_dict = dict(borough_counts)
    viz_engine.create_ascii_pie_chart(borough_dict, "Crashes by Borough")
    console.print(f"[bold blue]📊 Borough Summary:")
    console.print(f"[cyan]   • Total crashes: {{len(df):,}}")

elif any(word in query_text for word in ['time', 'hour', 'when']):
    # User wants time-based breakdown
    df_copy = df.copy()
    try:
        # Handle time-only format properly
        df_copy['HOUR'] = pd.to_datetime(df_copy['CRASH TIME'], format='%H:%M', errors='coerce').dt.hour
    except:
        # Fallback for different time formats
        df_copy['HOUR'] = pd.to_datetime(df_copy['CRASH TIME'], errors='coerce').dt.hour
    hour_ranges = pd.cut(df_copy['HOUR'], bins=[0, 6, 12, 18, 24], 
                        labels=['Night (12AM-6AM)', 'Morning (6AM-12PM)', 'Afternoon (12PM-6PM)', 'Evening (6PM-12AM)'])
    time_counts = hour_ranges.value_counts()
    time_dict = dict(time_counts)
    viz_engine.create_ascii_pie_chart(time_dict, "Crashes by Time of Day")
    console.print(f"[bold blue]📊 Time Distribution Summary:")
    console.print(f"[cyan]   • Total crashes analyzed: {{len(df):,}}")

elif any(location in query_text for location in ['queens', 'brooklyn', 'manhattan', 'bronx', 'staten']):
    # User wants specific location factors
    if 'queens' in query_text:
        location_filter = 'QUEENS'
        title_location = "Queens"
    elif 'brooklyn' in query_text:
        location_filter = 'BROOKLYN' 
        title_location = "Brooklyn"
    elif 'manhattan' in query_text:
        location_filter = 'MANHATTAN'
        title_location = "Manhattan"
    elif 'bronx' in query_text:
        location_filter = 'BRONX'
        title_location = "Bronx"
    elif 'staten' in query_text:
        location_filter = 'STATEN ISLAND'
        title_location = "Staten Island"
    
    filtered_data = df[df['BOROUGH'] == location_filter]
    if filtered_data.empty:
        console.print(f"[yellow]No crash data found for {{title_location}}")
    else:
        if 'CONTRIBUTING FACTOR VEHICLE 1' in df.columns:
            factor_counts = filtered_data['CONTRIBUTING FACTOR VEHICLE 1'].value_counts().head(5)
            factor_dict = dict(factor_counts)
            viz_engine.create_ascii_pie_chart(factor_dict, f"{{title_location}} Crashes by Contributing Factor")
        else:
            console.print("[yellow]Contributing factor data not available")
        console.print(f"[bold blue]📊 {{title_location}} Summary:")
        console.print(f"[cyan]   • Total crashes: {{len(filtered_data):,}}")

else:
    # Default: show contributing factors for all crashes
    if 'CONTRIBUTING FACTOR VEHICLE 1' in df.columns:
        factor_counts = df['CONTRIBUTING FACTOR VEHICLE 1'].value_counts().head(5)
        factor_dict = dict(factor_counts)
        viz_engine.create_ascii_pie_chart(factor_dict, "All NYC Crash Contributing Factors")
        console.print(f"[bold blue]📊 Contributing Factor Summary:")
        console.print(f"[cyan]   • Total crashes analyzed: {{len(df):,}}")
    else:
        console.print("[yellow]Contributing factor data not available in dataset")
"""
    
    def _generate_simple_answer(self, query: str, analysis: Dict[str, Any]) -> str:
        """Generate code for simple numerical answers without visualizations"""
        return f"""
import pandas as pd

# Extract what the user is asking for from the query
query_text = "{query.lower()}"

if any(word in query_text for word in ['how many', 'count', 'number']):
    if any(location in query_text for location in ['queens', 'brooklyn', 'manhattan', 'bronx', 'staten']):
        # Count crashes in specific borough
        if 'queens' in query_text:
            location = 'QUEENS'
            location_name = 'Queens'
        elif 'brooklyn' in query_text:
            location = 'BROOKLYN'
            location_name = 'Brooklyn' 
        elif 'manhattan' in query_text:
            location = 'MANHATTAN'
            location_name = 'Manhattan'
        elif 'bronx' in query_text:
            location = 'BRONX'
            location_name = 'Bronx'
        elif 'staten' in query_text:
            location = 'STATEN ISLAND'
            location_name = 'Staten Island'
        
        crash_count = len(df[df['BOROUGH'] == location])
        console.print(f"[bold blue]{{crash_count:,}} crashes happened in {{location_name}}.")
        
    else:
        # Total crash count
        total_crashes = len(df)
        console.print(f"[bold blue]{{total_crashes:,}} total crashes in the dataset.")

elif 'injured' in query_text or 'injury' in query_text:
    if 'NUMBER OF PERSONS INJURED' in df.columns:
        total_injured = df['NUMBER OF PERSONS INJURED'].sum()
        console.print(f"[bold blue]{{total_injured:,}} people were injured in crashes.")
    else:
        console.print("[yellow]Injury data not available in dataset.")

elif 'killed' in query_text or 'death' in query_text or 'fatal' in query_text:
    if 'NUMBER OF PERSONS KILLED' in df.columns:
        total_killed = df['NUMBER OF PERSONS KILLED'].sum()
        console.print(f"[bold red]{{total_killed:,}} people were killed in crashes.")
    else:
        console.print("[yellow]Fatality data not available in dataset.")

else:
    # General question - provide total count
    total_crashes = len(df)
    console.print(f"[bold blue]There are {{total_crashes:,}} crashes in the dataset.")
"""
    
    def _generate_basic_fallback(self, query: str) -> str:
        """Generate basic fallback code"""
        return f"""
import pandas as pd
import numpy as np

# Display basic information about the query
console.print("[bold yellow]Processing: {query[:50]}...")
console.print(f"[dim]Dataset shape: {{df.shape}}")

# Show first few rows
sample_data = df.head(5).to_dict('records')
# Include ALL columns from the dataset
all_columns = list(df.columns)
viz_engine.create_rich_table(sample_data, "Data Sample (First 5 Records)", all_columns)

# Display basic statistics for numeric columns
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if numeric_cols:
    console.print(f"[bold blue]Numeric columns: {{', '.join(numeric_cols[:5])}}")
    # Show stats for first numeric column
    first_numeric = numeric_cols[0]
    viz_engine.display_statistics(df[first_numeric].dropna().values, f"Statistics: {{first_numeric}}")
else:
    console.print("[yellow]No numeric columns found")
"""
    
    def enhance_code_with_error_handling(self, code: str) -> str:
        """Add comprehensive error handling to generated code"""
        
        enhanced_code = f"""
try:
{self._indent_code(code, 4)}
except Exception as e:
    console.print(f"[bold red]❌ Error executing visualization: {{str(e)}}")
    console.print("[dim]Attempting basic data display...")
    
    # Fallback: show basic data info
    console.print(f"Dataset shape: {{df.shape}}")
    console.print("\\nColumn types:")
    for col, dtype in df.dtypes.items():
        console.print(f"  {{col}}: {{dtype}}")
"""
        
        return enhanced_code
    
    def _indent_code(self, code: str, spaces: int) -> str:
        """Indent code by specified number of spaces"""
        indent = " " * spaces
        return "\n".join(indent + line for line in code.split("\n"))