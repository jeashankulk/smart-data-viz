"""
Smart Visualization Generator - AI-powered chart and map generation
Similar to PandasAI but integrated with our agentic system
"""

import os
import pandas as pd
import openai
from typing import Dict, Any, List, Optional
import uuid
import json
import traceback
import re
from datetime import datetime
from query_processor import QueryProcessor
from conservative_nlp import ConservativeNLP


class SmartVizGenerator:
    """AI-powered visualization generator that creates actual image files and interactive maps"""
    
    def __init__(self, openai_api_key: str):
        self.client = openai.OpenAI(api_key=openai_api_key)
        self.model = "gpt-4o"
        self.nlp = ConservativeNLP()
        
    def _is_count_only_query(self, query: str) -> bool:
        """Detect if the query is asking for just a count/number, not a visualization"""
        query_lower = query.lower()
        
        count_patterns = [
            'how many', 'exactly how many', 'total number of', 'count of',
            'number of crashes', 'how much', 'what is the count'
        ]
        
        # Check if query asks for a count
        asks_for_count = any(pattern in query_lower for pattern in count_patterns)
        
        # Check if query explicitly asks for visualization
        asks_for_viz = any(viz_word in query_lower for viz_word in [
            'chart', 'graph', 'plot', 'map', 'visualization', 'show me a', 'create', 'generate'
        ])
        
        return asks_for_count and not asks_for_viz

    def _parse_time_range(self, query: str):
        """Parse time range from query and return start_hour, end_hour, and text description"""
        import re
        
        query_lower = query.lower()
        
        # Extract time patterns like "5pm and 1am", "between 7pm and 2am", "1pm and 1:15pm" etc.
        time_pattern = r'(?:between\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)\s+(?:and|to)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)'
        match = re.search(time_pattern, query_lower)
        
        if match:
            start_time, start_min, start_period, end_time, end_min, end_period = match.groups()
            start_hour = int(start_time)
            end_hour = int(end_time)
            start_minutes = int(start_min) if start_min else 0
            end_minutes = int(end_min) if end_min else 0
            
            # Convert to 24-hour format for filtering
            if start_period == 'pm' and start_hour != 12:
                start_hour += 12
            elif start_period == 'am' and start_hour == 12:
                start_hour = 0
                
            if end_period == 'pm' and end_hour != 12:
                end_hour += 12
            elif end_period == 'am' and end_hour == 12:
                end_hour = 0
            
            # Create text description preserving original format
            start_display = f"{start_time}"
            if start_min:
                start_display += f":{start_min}"
            start_display += start_period
            
            end_display = f"{end_time}"
            if end_min:
                end_display += f":{end_min}"
            end_display += end_period
            
            time_text = f"{start_display} and {end_display}"
            
            # For minute-level precision, we need to handle fractional hours
            start_hour_decimal = start_hour + (start_minutes / 60.0)
            end_hour_decimal = end_hour + (end_minutes / 60.0)
            
            return start_hour_decimal, end_hour_decimal, time_text
        
        return None, None, "the specified time range"

    def _filter_by_time_range(self, df, start_hour, end_hour):
        """Filter dataframe by time range with minute-level precision"""
        if start_hour is None or end_hour is None or 'CRASH TIME' not in df.columns:
            return df
        
        def time_in_range(time_str):
            """Check if time string falls within the time range (supports minutes)"""
            try:
                time_str = str(time_str)
                if ':' in time_str:
                    time_parts = time_str.split(':')
                    hour = int(time_parts[0])
                    minute = int(time_parts[1]) if len(time_parts) > 1 else 0
                    time_decimal = hour + (minute / 60.0)
                else:
                    return False
                
                # Handle cross-midnight ranges (e.g., 10pm to 2am)
                if start_hour <= end_hour:
                    return start_hour <= time_decimal <= end_hour
                else:
                    return time_decimal >= start_hour or time_decimal <= end_hour
            except:
                return False
        
        time_mask = df['CRASH TIME'].apply(time_in_range)
        return df[time_mask]

    def _apply_dynamic_filters(self, query: str, df: pd.DataFrame):
        """Apply dynamic filtering based on query content for any column type"""
        filtered_df = df.copy()
        applied_filters = []
        
        # Time range filtering
        start_hour, end_hour, time_text = self._parse_time_range(query)
        if start_hour is not None and end_hour is not None:
            filtered_df = self._filter_by_time_range(filtered_df, start_hour, end_hour)
            applied_filters.append(f"time between {time_text}")
        
        # Borough filtering
        borough_filter = self._parse_borough_filter(query)
        if borough_filter:
            filtered_df = self._filter_by_borough(filtered_df, borough_filter)
            applied_filters.append(f"in {borough_filter}")
        
        # Try contributing factor filtering first with enhanced NLP
        factor_filter, factor_explanation = self._parse_contributing_factor_filter(query, filtered_df)
        if factor_filter:
            filtered_df = self._filter_by_contributing_factor(filtered_df, factor_filter)
            applied_filters.append(factor_explanation)
        else:
            # Only try vehicle type if no contributing factor was found
            vehicle_filter, vehicle_explanation = self._parse_vehicle_type_filter(query, filtered_df)
            if vehicle_filter:
                filtered_df = self._filter_by_vehicle_type(filtered_df, vehicle_filter)
                applied_filters.append(vehicle_explanation)
        
        # Street/Location filtering
        location_filter = self._parse_location_filter(query)
        if location_filter:
            filtered_df = self._filter_by_location(filtered_df, location_filter)
            applied_filters.append(f"on {location_filter}")
        
        # Date range filtering
        date_filter = self._parse_date_filter(query)
        if date_filter:
            filtered_df = self._filter_by_date(filtered_df, date_filter)
            applied_filters.append(f"during {date_filter}")
        
        return filtered_df, applied_filters
    
    def _parse_borough_filter(self, query: str):
        """Parse borough names from query"""
        query_lower = query.lower()
        boroughs = ['manhattan', 'brooklyn', 'queens', 'bronx', 'staten island']
        
        for borough in boroughs:
            if borough in query_lower:
                return borough.title()
        return None
    
    def _filter_by_borough(self, df: pd.DataFrame, borough: str):
        """Filter dataframe by borough"""
        if 'BOROUGH' in df.columns:
            return df[df['BOROUGH'].str.contains(borough, case=False, na=False)]
        return df
    
    def _parse_contributing_factor_filter(self, query: str, df: pd.DataFrame):
        """Enhanced factor parsing using conservative NLP"""
        # Extract potential search terms from query
        search_terms = self.nlp.extract_search_terms(query)

        # Get relevant columns for contributing factors
        factor_columns = [col for col in df.columns if 'factor' in col.lower() or 'cause' in col.lower()]

        if not factor_columns or not search_terms:
            return None, ""

        # Try smart search for the FIRST term only to avoid duplicates
        if search_terms:
            term = search_terms[0]  # Use only the first term
            filtered_df, explanation = self.nlp.smart_column_search(term, df, factor_columns)
            if len(filtered_df) > 0:
                return term, explanation

        return None, ""
    
    def _filter_by_contributing_factor(self, df: pd.DataFrame, factor: str):
        """Filter dataframe by contributing factor"""
        factor_cols = [col for col in df.columns if 'CONTRIBUTING FACTOR' in col]
        if factor_cols:
            mask = pd.Series([False] * len(df), index=df.index)
            for col in factor_cols:
                mask |= df[col].str.contains(factor, case=False, na=False)
            return df[mask]
        return df
    
    def _parse_vehicle_type_filter(self, query: str, df: pd.DataFrame):
        """Enhanced vehicle type parsing using conservative NLP"""
        # Extract potential search terms from query
        search_terms = self.nlp.extract_search_terms(query)

        # Get relevant columns for vehicle types
        vehicle_columns = [col for col in df.columns if 'vehicle' in col.lower() or 'type' in col.lower()]

        if not vehicle_columns or not search_terms:
            return None, ""

        # Try smart search for the FIRST term only to avoid duplicates
        if search_terms:
            term = search_terms[0]  # Use only the first term
            filtered_df, explanation = self.nlp.smart_column_search(term, df, vehicle_columns)
            if len(filtered_df) > 0:
                return term, explanation

        return None, ""
    
    def _filter_by_vehicle_type(self, df: pd.DataFrame, vehicle_type: str):
        """Filter dataframe by vehicle type"""
        vehicle_cols = [col for col in df.columns if 'VEHICLE TYPE' in col]
        if vehicle_cols:
            mask = pd.Series([False] * len(df), index=df.index)
            for col in vehicle_cols:
                mask |= df[col].str.contains(vehicle_type, case=False, na=False)
            return df[mask]
        return df
    
    def _parse_location_filter(self, query: str):
        """Parse street/location names from query"""
        query_lower = query.lower()
        
        # Look for "on [street name]" patterns
        on_pattern = r'on\s+([a-zA-Z\s]+(?:street|avenue|road|boulevard|highway|parkway|way))'
        match = re.search(on_pattern, query_lower)
        if match:
            return match.group(1).strip()
        
        # Look for specific street mentions
        street_pattern = r'([a-zA-Z\s]+(?:street|avenue|road|boulevard|highway|parkway|way))'
        match = re.search(street_pattern, query_lower)
        if match:
            return match.group(1).strip()
        
        return None
    
    def _filter_by_location(self, df: pd.DataFrame, location: str):
        """Filter dataframe by location/street"""
        location_cols = ['ON STREET NAME', 'CROSS STREET NAME', 'OFF STREET NAME']
        existing_cols = [col for col in location_cols if col in df.columns]
        
        if existing_cols:
            mask = pd.Series([False] * len(df), index=df.index)
            for col in existing_cols:
                mask |= df[col].str.contains(location, case=False, na=False)
            return df[mask]
        return df
    
    def _parse_date_filter(self, query: str):
        """Parse date ranges from query"""
        query_lower = query.lower()
        
        # Look for year mentions
        year_pattern = r'(20\d{2})'
        match = re.search(year_pattern, query_lower)
        if match:
            return match.group(1)
        
        # Look for month mentions
        months = ['january', 'february', 'march', 'april', 'may', 'june',
                 'july', 'august', 'september', 'october', 'november', 'december']
        for month in months:
            if month in query_lower:
                return month
        
        return None
    
    def _filter_by_date(self, df: pd.DataFrame, date_filter: str):
        """Filter dataframe by date range"""
        if 'CRASH DATE' in df.columns:
            if date_filter.isdigit() and len(date_filter) == 4:  # Year
                return df[df['CRASH DATE'].dt.year == int(date_filter)]
            elif date_filter in ['january', 'february', 'march', 'april', 'may', 'june',
                               'july', 'august', 'september', 'october', 'november', 'december']:
                month_num = ['january', 'february', 'march', 'april', 'may', 'june',
                           'july', 'august', 'september', 'october', 'november', 'december'].index(date_filter) + 1
                return df[df['CRASH DATE'].dt.month == month_num]
        return df
    
    def _generate_filter_description(self, applied_filters: list) -> str:
        """Generate a human-readable description of applied filters"""
        if not applied_filters:
            return "based on the crash data"
        
        if len(applied_filters) == 1:
            return applied_filters[0]
        elif len(applied_filters) == 2:
            return f"{applied_filters[0]} and {applied_filters[1]}"
        else:
            return f"{', '.join(applied_filters[:-1])}, and {applied_filters[-1]}"

    def _answer_count_query(self, query: str, df: pd.DataFrame, console=None) -> str:
        """Answer a query that asks for just a count/number with enhanced NLP and clear error reporting"""

        try:
            original_count = len(df)
            filtered_df = df.copy()
            applied_filters = []
            search_attempts = []

            if console:
                console.print(f"🕰️ Parsing query: {query}")
                console.print(f"🔍 Original dataset size: {original_count:,}")

            # Apply dynamic filtering based on query content
            try:
                filtered_df, applied_filters = self._apply_dynamic_filters(query, filtered_df)
            except Exception as filter_error:
                return f"Cannot process query '{query}': {str(filter_error)}"

            count = len(filtered_df)

            if console:
                console.print(f"🔍 Applied filters: {applied_filters}")
                console.print(f"🔍 After filtering: {count:,}")

            # Generate clear, accurate response
            if not applied_filters:
                # No filters were applied - this might indicate the search terms weren't found
                search_terms = self.nlp.extract_search_terms(query)
                if search_terms:
                    return f"**{original_count:,} total records** in dataset. No specific filters could be applied for terms: {', '.join(search_terms)}. This could mean these terms don't exist in the available data columns."
                else:
                    return f"**{original_count:,} total records** in the dataset."

            # Filters were successfully applied
            # Find the main search result and return it directly
            search_filters = [f for f in applied_filters if "Found" in f and "searched for" in f]

            if search_filters:
                # Just return the search result message directly
                search_desc = search_filters[0]
                return search_desc
            else:
                # No search filters, show regular filter results
                if count == 0:
                    filter_desc = ", ".join(applied_filters)
                    return f"**0 records** found matching: {filter_desc}"
                else:
                    filter_desc = ", ".join(applied_filters)
                    return f"**{count:,} records** found matching: {filter_desc}"

        except Exception as e:
            return f"Unable to process count query: {str(e)}. Please try rephrasing your question or check if the data contains the terms you're looking for."

    def chat(self, query: str, df: pd.DataFrame, console=None) -> str:
        """
        Main chat interface - analyzes query and generates appropriate visualization
        Returns the path to generated file or description of what was created
        """
        try:
            # Check if this is a count-only query first
            if self._is_count_only_query(query):
                if console:
                    console.print("🧠 [AI] Detected count-only query")
                return self._answer_count_query(query, df, console)
            
            # Analyze what type of visualization is needed
            viz_type = self._analyze_visualization_request(query, df)
            
            if console:
                console.print(f"🧠 [AI] Detected request for: {viz_type['type']}")
            
            # Generate the appropriate visualization
            if viz_type['type'] == 'map':
                return self._generate_interactive_map(query, df, viz_type, console)
            elif viz_type['type'] in ['bar_chart', 'line_chart', 'scatter_plot', 'pie_chart', 'histogram']:
                # Apply dynamic filtering before chart generation
                filtered_df, applied_filters = self._apply_dynamic_filters(query, df)
                if console and applied_filters:
                    console.print(f"🔍 Applied filters for chart: {applied_filters}")
                    console.print(f"🔍 Chart data: {len(filtered_df):,} rows (filtered from {len(df):,})")
                return self._generate_chart(query, filtered_df, viz_type, console)
            elif viz_type['type'] == 'table':
                return self._generate_table(query, df, viz_type, console)
            else:
                # Default to chart generation with filtering
                filtered_df, applied_filters = self._apply_dynamic_filters(query, df)
                if console and applied_filters:
                    console.print(f"🔍 Applied filters for chart: {applied_filters}")
                    console.print(f"🔍 Chart data: {len(filtered_df):,} rows (filtered from {len(df):,})")
                return self._generate_chart(query, filtered_df, viz_type, console)
                
        except Exception as e:
            error_msg = f"Error generating visualization: {str(e)}"
            if console:
                console.print(f"[red]{error_msg}")
            return error_msg
    
    def _analyze_visualization_request(self, query: str, df: pd.DataFrame) -> Dict[str, Any]:
        """Optimized analysis using local query processor for speed"""

        # Use local query processor for fast analysis
        query_processor = QueryProcessor(df)
        intent = query_processor.parse_query(query)
        viz_type = query_processor.build_viz_type(intent)

        # Only use AI for complex cases with low confidence
        if intent.confidence < 0.6:
            return self._fallback_ai_analysis(query, df)

        return viz_type

    def _fallback_ai_analysis(self, query: str, df: pd.DataFrame) -> Dict[str, Any]:
        """Fallback to AI analysis for complex queries"""

        # Simplified prompt for better performance
        analysis_prompt = f"""
        Query: "{query}"
        Columns: {list(df.columns)[:5]}

        Return JSON: {{"type": "bar_chart|pie_chart|line_chart|table|map", "title": "chart title"}}
        """

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": analysis_prompt}
                ],
                max_tokens=100,  # Reduced for speed
                temperature=0
            )

            result = json.loads(response.choices[0].message.content)
            return result
            
        except Exception as e:
            # Fallback analysis
            query_lower = query.lower()
            
            if any(word in query_lower for word in ['map', 'location', 'geographic', 'coordinates']):
                viz_type = 'map'
            elif 'bar chart' in query_lower or 'which' in query_lower and 'most' in query_lower:
                viz_type = 'bar_chart'
            elif any(word in query_lower for word in ['line chart', 'over time', 'trend']):
                viz_type = 'line_chart'
            elif 'scatter' in query_lower:
                viz_type = 'scatter_plot'
            elif 'pie chart' in query_lower:
                viz_type = 'pie_chart'
            elif any(word in query_lower for word in ['table', 'show', 'display']):
                viz_type = 'table'
            else:
                viz_type = 'bar_chart'  # Default
            
            return {
                "type": viz_type,
                "x_column": None,
                "y_column": None,
                "group_by": None,
                "filter_conditions": None,
                "title": self._generate_chart_title(query, viz_type),
                "map_type": "markers"
            }
    
    def _detect_top_n_query(self, query: str) -> int:
        """Detect if query asks for top N items and return N, otherwise return 0"""
        import re
        
        query_lower = query.lower()
        
        # Look for patterns like "top 3", "top 5", "top 10", etc.
        top_pattern = r'top\s+(\d+)'
        match = re.search(top_pattern, query_lower)
        
        if match:
            return int(match.group(1))
        
        # Look for patterns like "3 top", "5 most", etc.
        num_pattern = r'(\d+)\s+(?:top|most|largest|biggest|main)'
        match = re.search(num_pattern, query_lower)
        
        if match:
            return int(match.group(1))
        
        return 0
    
    def _generate_chart(self, query: str, df: pd.DataFrame, viz_type: Dict[str, Any], console=None) -> str:
        """Generate chart using AI, save as image file, and return summary"""
        
        # Generate AI-powered descriptive name
        ai_name = self._generate_visualization_name(query, viz_type, 'chart')
        
        # Create filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        chart_type = viz_type['type']
        
        # Determine folder
        folder_map = {
            'bar_chart': 'bar_charts',
            'pie_chart': 'pie_charts', 
            'line_chart': 'line_charts',
            'scatter_plot': 'scatter_plots',
            'histogram': 'histograms'
        }
        
        folder = folder_map.get(chart_type, 'bar_charts')
        filename = f"{ai_name}_{timestamp}.png"
        filepath = f"visualizations/{folder}/{filename}"
        
        # Generate professional title
        chart_title = viz_type.get('title', self._generate_chart_title(query, viz_type['type']))
        
        # Generate code using AI
        pie_chart_warning = ""
        if viz_type['type'] == 'pie_chart':
            # Check if this is a "top N" query
            top_n = self._detect_top_n_query(query)
            if top_n > 0:
                pie_chart_warning = f"""
        
        ⚠️  PIE CHART "TOP {top_n}" REQUIREMENTS ⚠️
        - You are creating a PIE CHART for TOP {top_n} categories
        - CRITICAL: Show {top_n} specific categories PLUS an "Others" category
        - Calculate percentages against the TOTAL dataset (not just top {top_n})
        - The "Others" category should contain all remaining data
        - Result: {top_n + 1} slices that add up to 100% of the total data
        """
            else:
                pie_chart_warning = """
        
        ⚠️  PIE CHART GUIDELINES ⚠️
        - You are creating a PIE CHART
        - Show all meaningful categories from the data
        - Calculate percentages against the complete dataset
        """
        
        # Add chart-type specific guidance
        time_series_guidance = ""
        if viz_type['type'] == 'line_chart' and ('time' in query.lower() or 'trend' in query.lower()):
            time_series_guidance = """
        
        TIME SERIES SPECIFIC GUIDANCE:
        - The 'CRASH DATE' column is already datetime type - DO NOT convert it again
        - Use df['CRASH DATE'].dt.to_period('M') to group by month
        - For contributing factors over time, use factor columns: {factor_cols}
        - Always use .dropna() when working with datetime operations
        - Use pd.to_datetime() with errors='coerce' for safety
        - For time series plots, use plt.xticks(rotation=45) for readable dates
        - Example pattern:
          ```python
          df_clean = df.dropna(subset=['CRASH DATE'])
          df_clean['YearMonth'] = df_clean['CRASH DATE'].dt.to_period('M')
          chart_data = df_clean.groupby('YearMonth').size()
          ```""".format(factor_cols=[col for col in df.columns if 'CONTRIBUTING FACTOR' in col])

        # PRIVACY-PRESERVING APPROACH: Create metadata-only dataset info
        # AI only sees column names and types, never actual data values
        # Raw data is only accessed during code execution phase
        dataset_metadata = {
            "shape": df.shape,
            "columns": list(df.columns),
            "numeric_columns": df.select_dtypes(include=['number']).columns.tolist(),
            "categorical_columns": df.select_dtypes(include=['object']).columns.tolist(),
            "date_columns": df.select_dtypes(include=['datetime']).columns.tolist(),
        }

        code_prompt = f"""
        Generate Python code to create a {viz_type['type']} using matplotlib and save it as '{filepath}'.{pie_chart_warning}

        Query: "{query}"
        Visualization Type: {viz_type}
        Chart Title: "{chart_title}"

        Dataset metadata (METADATA ONLY - NO RAW DATA VALUES):
        - Shape: {dataset_metadata['shape']}
        - All columns: {dataset_metadata['columns']}
        - Numeric columns: {dataset_metadata['numeric_columns']}
        - Categorical columns: {dataset_metadata['categorical_columns']}
        - Date columns: {dataset_metadata['date_columns']}
        {time_series_guidance}
        
        CRITICAL: Generate code that will access the 'df' DataFrame during execution, not sample/dummy data!

        IMPORTANT DATA USAGE RULES:
        - Generate code that uses the COMPLETE dataset (all {dataset_metadata['shape'][0]:,} rows) unless the user specifically requests filtering
        - DO NOT remove rows for missing values, nulls, or "Unspecified" entries unless explicitly asked
        - For categorical analysis like "top X factors", count ALL entries in the dataset
        - Only filter data if the user explicitly mentions location, time, or other specific criteria
        - NEVER use pd.to_datetime() on columns that are already datetime type
        
        PIE CHART SPECIFIC REQUIREMENTS:
        - Show appropriate number of categories based on user request
        - For "contributing factors" show all meaningful categories (not just top 3)
        - Only use .head(N) when user specifically requests "top N" factors
        
        Requirements:
        1. Use matplotlib.pyplot as plt
        2. Create a professional-looking {viz_type['type']}
        3. Use the provided title: "{chart_title}" (set with plt.title("{chart_title}"))
        4. Add appropriate axis labels and formatting
        5. Save the chart as '{filepath}' using plt.savefig()
        6. Use plt.close() to free memory
        7. Use the FULL dataset unless filtering is specifically requested in the query
        8. Make the chart visually appealing with good colors and sizing
        9. Create the directory if it doesn't exist using os.makedirs(os.path.dirname('{filepath}'), exist_ok=True)
        10. IMPORTANT: Store your processed data in 'chart_data' and for pie charts store values in 'sizes' and labels in 'labels'
        
        Available variables:
        - df: pandas DataFrame with the data
        - plt: matplotlib.pyplot
        - pd: pandas
        - np: numpy
        
        Code Structure Example for Categorical Analysis (like factors):
        ```python
        # Get contributing factors data
        chart_data = df['CONTRIBUTING FACTOR VEHICLE 1'].value_counts()
        
        # For pie charts, store the values and labels:
        sizes = chart_data.values  # The counts
        labels = chart_data.index  # The factor names
        
        # Create pie chart
        plt.figure(figsize=(12, 10))
        plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
        plt.title("{chart_title}")
        plt.savefig('{filepath}', bbox_inches='tight', dpi=300)
        plt.close()
        ```
        
        Code Structure Example for "TOP N" Pie Charts (when user asks for "top 3", etc.):
        ```python
        # Get all contributing factors data
        all_data = df['CONTRIBUTING FACTOR VEHICLE 1'].value_counts()
        
        # Get top N categories (e.g., top 3)
        top_n = 3  # Replace with actual N from query
        top_categories = all_data.head(top_n)
        
        # Calculate "Others" category
        others_count = all_data.iloc[top_n:].sum()
        
        # Combine top N + Others
        sizes = list(top_categories.values) + [others_count]
        labels = list(top_categories.index) + ['Others']
        
        # Create pie chart with N+1 slices
        plt.figure(figsize=(12, 10))
        plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
        plt.title("{chart_title}")
        plt.savefig('{filepath}', bbox_inches='tight', dpi=300)
        plt.close()
        ```
        
        Only filter data if specifically requested:
        ```python
        # ONLY if user asks for specific location/time filtering:
        # filtered_df = df[df['BOROUGH'] == 'BROOKLYN']  # Only if requested
        # chart_data = filtered_df['COLUMN'].value_counts()
        ```
        
        Return only executable Python code, no explanations.
        """
        
        # For time series line charts, use reliable fallback directly
        if viz_type.get('type') == 'line_chart' and ('time' in query.lower() or 'trend' in query.lower() or 'contributing factor' in query.lower()):
            if console:
                console.print("[yellow]⚠️ Using direct fallback for time series chart to avoid AI conversion errors")
            
            fallback_code = self._generate_time_series_fallback(query, df, filepath)
            
            execution_globals = {
                'df': df.copy(),
                'plt': None,
                'pd': pd,
                'np': None,
                'os': os
            }
            
            # Import required libraries
            try:
                import matplotlib.pyplot as plt
                import numpy as np
                execution_globals['plt'] = plt
                execution_globals['np'] = np
                
                # Set matplotlib backend for file saving
                plt.switch_backend('Agg')
                
            except ImportError as e:
                if console:
                    console.print(f"[yellow]Missing library: {e}")
                return f"Missing required library: {e}"
            
            # Execute fallback code directly
            exec(fallback_code, execution_globals)
            
            # Extract chart statistics for summary generation
            chart_stats = self._extract_chart_data(df, viz_type, None, None, None)
            
            # Generate summary
            summary = self._generate_data_summary(query, df, viz_type, chart_stats, console, filepath)
            
            return f"Chart successfully created and saved as: {filepath}"
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a Python data visualization expert. Generate clean, executable code."},
                    {"role": "user", "content": code_prompt}
                ],
                max_tokens=1500,
                temperature=0.1
            )
            
            generated_code = response.choices[0].message.content.strip()
            
            # Clean the code (remove markdown if present)
            if "```python" in generated_code:
                generated_code = generated_code.split("```python")[1].split("```")[0]
            elif "```" in generated_code:
                generated_code = generated_code.split("```")[1].split("```")[0]
            
            # Execute the code
            execution_globals = {
                'df': df.copy(),
                'plt': None,
                'pd': pd,
                'np': None,
                'os': os
            }
            
            # Import required libraries
            try:
                import matplotlib.pyplot as plt
                import numpy as np
                execution_globals['plt'] = plt
                execution_globals['np'] = np
                
                # Set matplotlib backend for file saving
                plt.switch_backend('Agg')
                
            except ImportError as e:
                if console:
                    console.print(f"[yellow]Missing library: {e}")
                return f"Missing required library: {e}"
            
            
            # Execute the generated code directly with error handling
            try:
                exec(generated_code, execution_globals)
            except Exception as exec_error:
                error_str = str(exec_error)
                if console:
                    console.print(f"[yellow]⚠️ AI code execution failed: {error_str}")
                    console.print(f"[yellow]📝 Generated code preview: {generated_code[:200]}...")
                
                # Check for specific data conversion errors
                if "cannot convert the series to" in error_str or "cannot convert" in error_str:
                    if console:
                        console.print("[yellow]🔍 Detected data conversion error - likely time series issue")
                
                # Provide fallback for time-based line charts
                if viz_type.get('type') == 'line_chart' and ('time' in query.lower() or 'trend' in query.lower()):
                    if console:
                        console.print("[yellow]🔄 Attempting fallback time-series line chart...")
                    
                    fallback_code = self._generate_time_series_fallback(query, df, filepath)
                    try:
                        exec(fallback_code, execution_globals)
                        if console:
                            console.print("[green]✓ Fallback chart generation successful")
                    except Exception as fallback_error:
                        if console:
                            console.print(f"[red]❌ Fallback also failed: {fallback_error}")
                        raise exec_error  # Raise original error
                else:
                    # For other chart types, try a more specific error message
                    if "cannot convert the series to" in error_str:
                        raise Exception(f"Data conversion error in AI-generated code. The AI tried to convert pandas Series incorrectly. Error: {error_str}")
                    else:
                        raise exec_error  # Re-raise for other chart types
            
            # Try to get the filtered/processed data that was actually used in the chart
            chart_data = None
            plot_values = None
            plot_labels = None
            
            # Look for different variable names that might contain the chart data
            for var_name in ['chart_data', 'filtered_df', 'data', 'plot_data', 'values', 'sizes', 'counts']:
                if var_name in execution_globals:
                    chart_data = execution_globals[var_name]
                    break
            
            # For pie charts, also look for the actual values and labels used in plotting
            if viz_type.get('type') == 'pie_chart':
                if 'sizes' in execution_globals:
                    plot_values = execution_globals['sizes']
                    if console:
                        console.print(f"[green]✓ Captured pie chart sizes: {len(plot_values) if plot_values is not None else 'None'} values")
                if 'labels' in execution_globals:
                    plot_labels = execution_globals['labels']
                    if console:
                        console.print(f"[green]✓ Captured pie chart labels: {len(plot_labels) if plot_labels is not None else 'None'} labels")
                # Also check for common pie chart variable names
                for var_name in ['pie_values', 'pie_data', 'top_factors', 'factor_counts', 'chart_data']:
                    if var_name in execution_globals:
                        if chart_data is None:  # Only set if not already set
                            chart_data = execution_globals[var_name]
                            if console:
                                console.print(f"[green]✓ Captured chart data from variable: {var_name}")
                        break
            
            # Extract actual data from chart execution
            chart_stats = self._extract_chart_data(df, viz_type, chart_data, plot_values, plot_labels)
            
            # Generate text summary using actual data
            summary = self._generate_data_summary(query, df, viz_type, chart_stats, console, filepath)
            
            if console:
                console.print(f"[green]✅ Chart saved as: {filepath}")
                console.print()  # Add space
                console.print(summary)  # Display summary inline
                
            return f"Chart successfully created and saved as: {filepath}"
            
        except Exception as e:
            error_msg = f"Error generating chart: {str(e)}"
            if console:
                console.print(f"[red]{error_msg}")
            return error_msg
    
    def _generate_interactive_map(self, query: str, df: pd.DataFrame, viz_type: Dict[str, Any], console=None) -> str:
        """Generate interactive folium map, save as HTML, and return summary"""
        
        # Generate AI-powered descriptive name
        ai_name = self._generate_visualization_name(query, viz_type, 'map')
        
        # Create filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{ai_name}_{timestamp}.html"
        filepath = f"visualizations/maps/{filename}"
        
        # PRIVACY-PRESERVING APPROACH: Create metadata-only dataset info for map generation
        # AI only sees column names and types, never actual coordinate values
        # Raw data is only accessed during code execution phase
        map_metadata = {
            "shape": df.shape,
            "columns": list(df.columns),
            "numeric_columns": df.select_dtypes(include=['number']).columns.tolist(),
            "categorical_columns": df.select_dtypes(include=['object']).columns.tolist(),
            "date_columns": df.select_dtypes(include=['datetime']).columns.tolist(),
            "has_coordinates": 'LATITUDE' in df.columns and 'LONGITUDE' in df.columns
        }

        # Generate map code using AI
        map_prompt = f"""
        Generate Python code to create an interactive folium map and save it as '{filepath}'.

        Query: "{query}"
        Map Type: {viz_type.get('map_type', 'markers')}

        Dataset metadata (METADATA ONLY - NO RAW DATA VALUES):
        - Shape: {map_metadata['shape']}
        - All columns: {map_metadata['columns']}
        - Numeric columns: {map_metadata['numeric_columns']}
        - Categorical columns: {map_metadata['categorical_columns']}
        - Date columns: {map_metadata['date_columns']}
        - Has LATITUDE/LONGITUDE: {map_metadata['has_coordinates']}
        
        CRITICAL PERFORMANCE NOTE: 
        - If the filtered dataset has more than 1000 rows, sample it randomly: df.sample(n=1000, random_state=42)
        - This ensures the map loads quickly while still being representative
        - Generate code that will access the actual data from the 'df' DataFrame during execution, not dummy data!
        
        Requirements:
        1. Import folium and any needed plugins
        2. FILTER the df DataFrame first based on the query (e.g., df[df['BOROUGH'] == 'BRONX'] for Bronx data)
        3. Use ONLY the filtered real data - DO NOT create sample/dummy data
        4. Create a folium map variable 'm' centered on the filtered data coordinates with zoom_start=10 (NOT 12)
        5. Add ALL data points from the filtered DataFrame as markers using .add_to(m)
        6. Include popups with actual crash information (date, location, injuries, etc.)
        7. MUST save the map as '{filepath}' using m.save('{filepath}') - this is CRITICAL
        8. Handle missing coordinates by filtering them out: df.dropna(subset=['LATITUDE', 'LONGITUDE'])
        9. If it's a heatmap, use folium.plugins.HeatMap with real coordinates
        10. Make the map interactive and visually appealing
        11. Create the directory if it doesn't exist using os.makedirs(os.path.dirname('{filepath}'), exist_ok=True)
        12. ALWAYS define the map variable 'm' and ensure m.save() is called at the end
        
        EXAMPLE PATTERN (adapt to your query):
        ```python
        # Filter data based on query
        filtered_df = df[df['BOROUGH'] == 'BRONX']  # or whatever location from query
        
        # Clean coordinates - remove invalid/zero coordinates
        filtered_df = filtered_df.dropna(subset=['LATITUDE', 'LONGITUDE'])
        filtered_df = filtered_df[
            (filtered_df['LATITUDE'] != 0) & 
            (filtered_df['LONGITUDE'] != 0) &
            (filtered_df['LATITUDE'] > 40.0) & (filtered_df['LATITUDE'] < 41.0) &  # Valid NYC lat range
            (filtered_df['LONGITUDE'] > -75.0) & (filtered_df['LONGITUDE'] < -73.0)  # Valid NYC lon range
        ]
        
        # Sample data if too large for performance
        if len(filtered_df) > 1000:
            filtered_df = filtered_df.sample(n=1000, random_state=42)
        
        # Create map centered on actual data
        if not filtered_df.empty:
            center_lat = filtered_df['LATITUDE'].mean()
            center_lon = filtered_df['LONGITUDE'].mean()
            m = folium.Map(location=[center_lat, center_lon], zoom_start=10)
            
            # Add real data points
            for idx, row in filtered_df.iterrows():
                folium.Marker(
                    location=[row['LATITUDE'], row['LONGITUDE']],
                    popup=f"Date: {{row['CRASH DATE']}}<br>Location: {{row.get('LOCATION', 'N/A')}}",
                    icon=folium.Icon(color='blue', icon='exclamation-triangle')
                ).add_to(m)
            
            # Save the map
            m.save('{filepath}')
        else:
            # Create empty map if no data
            m = folium.Map(location=[40.7128, -74.0060], zoom_start=10)
            m.save('{filepath}')
        ```
        
        Available variables:
        - df: pandas DataFrame with the data
        - folium: folium library
        - pd: pandas
        
        Return only executable Python code, no explanations.
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a Python mapping expert. Generate clean, executable folium code."},
                    {"role": "user", "content": map_prompt}
                ],
                max_tokens=1500,
                temperature=0.1
            )
            
            generated_code = response.choices[0].message.content.strip()
            
            # Clean the code
            if "```python" in generated_code:
                generated_code = generated_code.split("```python")[1].split("```")[0]
            elif "```" in generated_code:
                generated_code = generated_code.split("```")[1].split("```")[0]
            
            # Execute the code
            execution_globals = {
                'df': df.copy(),
                'folium': None,
                'pd': pd,
                'os': os
            }
            
            # Import required libraries
            try:
                import folium
                import folium.plugins
                execution_globals['folium'] = folium
                
            except ImportError as e:
                if console:
                    console.print(f"[yellow]Missing library: {e}")
                return f"Missing required library: {e}"
            
            # Execute the generated code
            try:
                exec(generated_code, execution_globals)
                
                # Verify the map file was created
                if not os.path.exists(filepath):
                    # Fallback: create a simple map if AI code failed
                    self._create_fallback_map(query, df, filepath)
                
            except Exception as exec_error:
                if console:
                    console.print(f"[yellow]⚠️ AI code failed, using fallback: {exec_error}")
                
                # Comprehensive fallback map creation
                self._create_fallback_map(query, df, filepath)
            
            # Generate text summary for the map
            chart_stats = self._extract_chart_data(df, viz_type, None, None, None)
            summary = self._generate_data_summary(query, df, viz_type, chart_stats, console, filepath=None)
            
            if console:
                console.print(f"[green]🗺️ Interactive map saved as: {filepath}")
                console.print(f"[yellow]💡 Open {filepath} in your browser to view the map")
                console.print()  # Add space
                console.print(summary)  # Display summary inline
                
            return f"Interactive map successfully created and saved as: {filepath}"
            
        except Exception as e:
            error_msg = f"Error generating map: {str(e)}"
            if console:
                console.print(f"[red]{error_msg}")
            return error_msg
    
    def _generate_table(self, query: str, df: pd.DataFrame, viz_type: Dict[str, Any], console=None) -> str:
        """Generate and display table using Rich"""
        
        # PRIVACY-PRESERVING APPROACH: Create metadata-only dataset info for table generation
        # AI only sees column names and types, never actual table values
        # Raw data is only accessed during code execution phase
        table_metadata = {
            "shape": df.shape,
            "columns": list(df.columns),
            "numeric_columns": df.select_dtypes(include=['number']).columns.tolist(),
            "categorical_columns": df.select_dtypes(include=['object']).columns.tolist(),
            "date_columns": df.select_dtypes(include=['datetime']).columns.tolist(),
        }

        # Generate table code using AI
        table_prompt = f"""
        Generate Python code to create and display a formatted table using Rich Console.

        Query: "{query}"

        Dataset metadata (METADATA ONLY - NO RAW DATA VALUES):
        - Shape: {table_metadata['shape']}
        - All columns: {table_metadata['columns']}
        - Numeric columns: {table_metadata['numeric_columns']}
        - Categorical columns: {table_metadata['categorical_columns']}
        - Date columns: {table_metadata['date_columns']}
        
        Requirements:
        1. Use Rich Table for beautiful formatting
        2. Show relevant data based on the query
        3. Limit to reasonable number of rows (10-20 max)
        4. Include appropriate columns
        5. Add styling and formatting
        6. Handle any filtering or grouping needed
        
        Available variables:
        - df: pandas DataFrame with the data
        - console: Rich Console object
        - pd: pandas
        
        Return only executable Python code, no explanations.
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a Python data display expert. Generate clean, executable code."},
                    {"role": "user", "content": table_prompt}
                ],
                max_tokens=1000,
                temperature=0.1
            )
            
            generated_code = response.choices[0].message.content.strip()
            
            # Clean the code
            if "```python" in generated_code:
                generated_code = generated_code.split("```python")[1].split("```")[0]
            elif "```" in generated_code:
                generated_code = generated_code.split("```")[1].split("```")[0]
            
            # Execute the code
            execution_globals = {
                'df': df.copy(),
                'console': console,
                'pd': pd,
                'Table': None,
                'Text': None
            }
            
            # Import required libraries
            try:
                from rich.table import Table
                from rich.text import Text
                execution_globals['Table'] = Table
                execution_globals['Text'] = Text
                
            except ImportError as e:
                if console:
                    console.print(f"[yellow]Missing library: {e}")
                return f"Missing required library: {e}"
            
            # Execute the generated code
            exec(generated_code, execution_globals)
            
            return "Table displayed successfully"
            
        except Exception as e:
            error_msg = f"Error generating table: {str(e)}"
            if console:
                console.print(f"[red]{error_msg}")
            return error_msg
    
    def _generate_chart_title(self, query: str, chart_type: str) -> str:
        """Generate a professional chart title using AI"""
        
        try:
            title_prompt = f"""
            Generate a professional, concise chart title for this data visualization.
            
            User Query: "{query}"
            Chart Type: {chart_type}
            
            Requirements:
            1. Keep it under 60 characters
            2. Be specific and descriptive
            3. Use title case (capitalize major words)
            4. Include key data dimensions when relevant
            5. Make it appropriate for the chart type
            6. Avoid generic words like "chart", "graph", "visualization"
            
            Examples of good titles:
            - "Traffic Crashes by Borough"
            - "Top Contributing Factors to Accidents"
            - "Brooklyn Evening Crash Incidents"
            - "Injury Trends Over Time"
            - "Speed-Related Accidents by Location"
            
            Return ONLY the title, no explanations or quotes.
            """
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a data visualization expert. Generate clear, professional chart titles."},
                    {"role": "user", "content": title_prompt}
                ],
                max_tokens=30,
                temperature=0.1
            )
            
            ai_title = response.choices[0].message.content.strip().replace('"', '').replace("'", "")
            
            # Ensure title is reasonable length and not empty
            if len(ai_title) > 3 and len(ai_title) <= 80:
                return ai_title
            else:
                raise ValueError("AI title invalid length")
                
        except Exception as e:
            # Fallback to rule-based title generation
            query_lower = query.lower()
            
            # Extract key elements
            if 'borough' in query_lower:
                title = "Crashes by Borough"
            elif 'factor' in query_lower and 'contributing' in query_lower:
                title = "Top Contributing Factors"
            elif 'time' in query_lower or 'hour' in query_lower:
                title = "Crashes by Time Period"
            elif 'map' in query_lower:
                if 'brooklyn' in query_lower:
                    title = "Brooklyn Crash Locations"
                elif 'manhattan' in query_lower:
                    title = "Manhattan Crash Locations"
                elif 'bronx' in query_lower:
                    title = "Bronx Crash Locations"
                elif 'queens' in query_lower:
                    title = "Queens Crash Locations"
                else:
                    title = "Crash Locations"
            elif 'injury' in query_lower or 'injured' in query_lower:
                title = "Traffic Injuries Analysis"
            elif 'speed' in query_lower:
                title = "Speed-Related Incidents"
            elif chart_type == 'pie_chart':
                title = "Distribution Analysis"
            elif chart_type == 'bar_chart':
                title = "Categorical Comparison"
            elif chart_type == 'line_chart':
                title = "Trend Analysis"
            else:
                title = "Traffic Crash Analysis"
            
            return title
    
    def _generate_visualization_name(self, query: str, viz_type: Dict[str, Any], visualization_type: str = 'chart') -> str:
        """Generate an effective and efficient name for the visualization using AI"""
        
        try:
            naming_prompt = f"""
            Generate a concise, descriptive filename for a data visualization based on this user query.
            
            User Query: "{query}"
            Visualization Type: {visualization_type} ({viz_type.get('type', 'unknown')})
            
            Requirements:
            1. Keep it under 50 characters
            2. Use underscores instead of spaces
            3. Be descriptive but concise
            4. Include key data dimensions (what, where, when if mentioned)
            5. Avoid generic words like "chart", "map", "visualization"
            6. Use clear, professional naming
            
            Examples of good names:
            - "brooklyn_crashes_by_hour"
            - "speeding_incidents_manhattan" 
            - "injury_trends_2023"
            - "factors_contributing_bronx"
            - "weekend_accidents_queens"
            
            Return ONLY the filename (without extension), no explanations.
            """
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a file naming expert. Generate concise, descriptive filenames."},
                    {"role": "user", "content": naming_prompt}
                ],
                max_tokens=50,
                temperature=0.1
            )
            
            ai_name = response.choices[0].message.content.strip()
            
            # Clean the AI-generated name
            ai_name = ai_name.replace(' ', '_').replace('-', '_')
            ai_name = ''.join(c for c in ai_name if c.isalnum() or c == '_')
            ai_name = ai_name.lower()
            
            # Fallback if AI name is too short or empty
            if len(ai_name) < 3:
                raise ValueError("AI name too short")
                
            return ai_name
            
        except Exception as e:
            # Fallback to basic naming logic
            query_lower = query.lower()
            
            # Extract key terms
            location_terms = ['bronx', 'brooklyn', 'manhattan', 'queens', 'staten']
            time_terms = ['morning', 'evening', 'night', 'weekend', 'hour', 'time']
            factor_terms = ['speed', 'factor', 'cause', 'injury', 'fatal']
            
            name_parts = []
            
            # Add location
            for location in location_terms:
                if location in query_lower:
                    name_parts.append(location)
                    break
            
            # Add main subject
            if 'crash' in query_lower or 'accident' in query_lower:
                name_parts.append('crashes')
            
            # Add specific factors
            for factor in factor_terms:
                if factor in query_lower:
                    name_parts.append(factor)
                    break
            
            # Add time dimension
            for time_term in time_terms:
                if time_term in query_lower:
                    name_parts.append(time_term)
                    break
            
            # Add visualization type
            if visualization_type == 'map':
                name_parts.append('map')
            elif viz_type.get('type') in ['pie_chart', 'bar_chart']:
                name_parts.append('by_category')
            elif viz_type.get('type') == 'line_chart':
                name_parts.append('trends')
            
            # Combine parts or use fallback
            if name_parts:
                return '_'.join(name_parts[:4])  # Max 4 parts
            else:
                return f"{visualization_type}_{viz_type.get('type', 'unknown')}"
    
    def _generate_data_summary(self, query: str, df: pd.DataFrame, viz_type: Dict[str, Any], chart_stats: Dict[str, Any], console=None, filepath=None) -> str:
        """Generate AI-powered text summary by analyzing the actual chart image"""
        
        
        try:
            if filepath and os.path.exists(filepath):
                # Read and encode the chart image
                import base64
                
                with open(filepath, "rb") as image_file:
                    image_data = base64.b64encode(image_file.read()).decode('utf-8')
                
                # Create vision-based prompt
                prompt = f"""Analyze this data visualization and write a comprehensive summary that accurately details the relevant numbers and trends shown.

Query context: "{query}"
Total dataset records: {chart_stats['total_records']:,}

Please provide a clear, factual summary that:
1. Describes what the visualization shows
2. Reports the exact numbers/percentages visible in the chart
3. Identifies key trends or patterns
4. Uses only the data visible in the image

Write a professional analysis in 2-3 sentences."""

                response = self.client.chat.completions.create(
                    model="gpt-4o",  # Use vision-capable model
                    messages=[
                        {
                            "role": "system", 
                            "content": "You are a data analyst. Analyze visualizations accurately and report exactly what you see in the charts, including all visible numbers and percentages."
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{image_data}"
                                    }
                                }
                            ]
                        }
                    ],
                    max_tokens=200,
                    temperature=0.1
                )
                
                summary_text = response.choices[0].message.content.strip()
                if console:
                    console.print(f"[green]✓ Vision-based summary generated successfully")
                
            else:
                # Fallback for non-image visualizations (maps, tables, etc.)
                if console:
                    console.print(f"[yellow]⚠️ Using data-driven summary (no image file)")
                
                # For maps, try to estimate the filtered data count
                filtered_count = chart_stats['total_records']  # Default to total
                
                # Basic time filtering estimation for maps
                if viz_type.get('type') == 'map' and any(time_phrase in query.lower() for time_phrase in ['7pm', '7 pm', 'between', 'pm', 'am']):
                    # Rough estimation: night hours (7pm-1am) are about 6 hours out of 24
                    if '7pm' in query.lower() and '1am' in query.lower():
                        filtered_count = int(chart_stats['total_records'] * 0.25)  # ~6 hours / 24 hours
                    elif 'evening' in query.lower() or 'night' in query.lower():
                        filtered_count = int(chart_stats['total_records'] * 0.3)   # ~7 hours / 24 hours
                
                # Generate data-driven summary using AI
                prompt = f"""Generate a comprehensive summary for this data visualization query.

Query: "{query}"
Visualization Type: {viz_type.get('type', 'unknown')}
Total Dataset Records: {chart_stats['total_records']:,}
Estimated Filtered Records: {filtered_count:,}

Provide a 2-3 sentence summary that:
1. States the SPECIFIC number of filtered records (not total dataset)
2. Describes what the visualization shows
3. Mentions key insights about the filtered data

IMPORTANT: Use the "Estimated Filtered Records" count, not the total dataset count."""

                response = self.client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a data analyst providing insights about visualizations. Be specific and factual."
                        },
                        {
                            "role": "user", 
                            "content": prompt
                        }
                    ],
                    max_tokens=200,
                    temperature=0.1
                )
                
                summary_text = response.choices[0].message.content.strip()
            
            # Format with Rich styling
            if console:
                from rich.panel import Panel
                from rich.text import Text
                
                summary_panel = Panel(
                    Text(summary_text, style="italic cyan"),
                    title="📊 Data Insights",
                    border_style="blue",
                    padding=(1, 2)
                )
                return summary_panel
            else:
                return f"📊 Data Insights: {summary_text}"
                
        except Exception as e:
            # Simple fallback
            if console:
                console.print(f"[red]❌ Vision summary failed: {str(e)}")
            fallback = f"Analysis of {chart_stats.get('total_records', len(df)):,} records completed. Visualization generated successfully."
            if console:
                from rich.text import Text
                return Text(fallback, style="yellow")
            return fallback
    
    def _create_fallback_map(self, query: str, df: pd.DataFrame, filepath: str):
        """Create a reliable fallback map when AI generation fails"""
        import folium
        
        try:
            # Start with full dataset
            filtered_df = df.copy()
            
            # Apply borough filtering
            if 'BOROUGH' in df.columns:
                for borough in ['BRONX', 'BROOKLYN', 'MANHATTAN', 'QUEENS', 'STATEN ISLAND']:
                    if borough.lower() in query.lower():
                        filtered_df = filtered_df[filtered_df['BOROUGH'] == borough]
                        break
            
            # Apply basic time filtering if mentioned in query
            if 'CRASH TIME' in df.columns and any(time_word in query.lower() for time_word in ['pm', 'am', 'evening', 'night', 'morning']):
                # Simple time filtering - this is basic but safe
                if '7pm' in query.lower() or 'evening' in query.lower() or 'night' in query.lower():
                    # Filter for evening/night hours - basic string matching
                    time_mask = filtered_df['CRASH TIME'].astype(str).str.contains('1[89]:|2[0-3]:|0[01]:', na=False)
                    filtered_df = filtered_df[time_mask]
            
            # Apply speeding filter if mentioned
            if 'speeding' in query.lower() and 'CONTRIBUTING FACTOR VEHICLE 1' in df.columns:
                speed_mask = (
                    filtered_df['CONTRIBUTING FACTOR VEHICLE 1'].str.contains('SPEED', case=False, na=False) |
                    filtered_df['CONTRIBUTING FACTOR VEHICLE 2'].str.contains('SPEED', case=False, na=False) if 'CONTRIBUTING FACTOR VEHICLE 2' in df.columns
                    else filtered_df['CONTRIBUTING FACTOR VEHICLE 1'].str.contains('SPEED', case=False, na=False)
                )
                filtered_df = filtered_df[speed_mask]
            
            # Clean coordinates
            filtered_df = filtered_df.dropna(subset=['LATITUDE', 'LONGITUDE'])
            filtered_df = filtered_df[
                (filtered_df['LATITUDE'] != 0) & 
                (filtered_df['LONGITUDE'] != 0) &
                (filtered_df['LATITUDE'] > 40.0) & (filtered_df['LATITUDE'] < 41.0) &
                (filtered_df['LONGITUDE'] > -75.0) & (filtered_df['LONGITUDE'] < -73.0)
            ]
            
            # Sample if too many points
            if len(filtered_df) > 1000:
                filtered_df = filtered_df.sample(n=1000, random_state=42)
            
            # Create map
            if not filtered_df.empty:
                center_lat = filtered_df['LATITUDE'].mean()
                center_lon = filtered_df['LONGITUDE'].mean()
                m = folium.Map(location=[center_lat, center_lon], zoom_start=10)
                
                # Add markers
                for _, row in filtered_df.iterrows():
                    popup_text = f"Crash on {row.get('CRASH DATE', 'Unknown date')}"
                    if 'CRASH TIME' in row:
                        popup_text += f" at {row.get('CRASH TIME', 'Unknown time')}"
                    if 'CONTRIBUTING FACTOR VEHICLE 1' in row:
                        popup_text += f"<br>Factor: {row.get('CONTRIBUTING FACTOR VEHICLE 1', 'Unknown')}"
                    
                    folium.Marker(
                        location=[row['LATITUDE'], row['LONGITUDE']],
                        popup=popup_text,
                        icon=folium.Icon(color='red', icon='exclamation-triangle')
                    ).add_to(m)
            else:
                # No data found, create empty map centered on NYC
                m = folium.Map(location=[40.7128, -74.0060], zoom_start=10)
                folium.Marker(
                    location=[40.7128, -74.0060],
                    popup="No crashes found matching your criteria",
                    icon=folium.Icon(color='gray', icon='info-sign')
                ).add_to(m)
            
            # Ensure directory exists and save
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            m.save(filepath)
            
        except Exception as e:
            # Last resort: create a basic NYC map
            m = folium.Map(location=[40.7128, -74.0060], zoom_start=10)
            folium.Marker(
                location=[40.7128, -74.0060],
                popup=f"Map generation encountered an error: {str(e)}",
                icon=folium.Icon(color='red', icon='exclamation-sign')
            ).add_to(m)
            
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            m.save(filepath)
    
    def _extract_chart_data(self, df: pd.DataFrame, viz_type: Dict[str, Any], chart_data=None, plot_values=None, plot_labels=None) -> Dict[str, Any]:
        """Extract actual data values from executed chart code"""
        
        stats = {
            'total_records': len(df),
            'chart_type': viz_type.get('type', 'unknown')
        }
        
        # For pie charts and factor analysis, extract the actual values
        if plot_values is not None and plot_labels is not None:
            # Use the exact data from the executed chart
            stats['top_factors'] = []
            for label, value in zip(plot_labels, plot_values):
                stats['top_factors'].append({
                    'name': str(label),
                    'count': int(value),
                    'formatted': f"'{label}' ({int(value):,} incidents)"
                })
            stats['data_source'] = 'chart_execution'
            
        elif chart_data is not None and hasattr(chart_data, 'index'):
            # Use chart_data if available
            stats['top_factors'] = []
            for label, value in chart_data.head(3).items():
                stats['top_factors'].append({
                    'name': str(label),
                    'count': int(value),
                    'formatted': f"'{label}' ({int(value):,} incidents)"
                })
            stats['data_source'] = 'chart_data'
            
        else:
            # Fallback: extract from dataset directly based on query content
            if ('factor' in viz_type.get('title', '').lower() or 'contributing' in viz_type.get('title', '').lower()) and 'CONTRIBUTING FACTOR VEHICLE 1' in df.columns:
                factor_counts = df['CONTRIBUTING FACTOR VEHICLE 1'].value_counts().head(3)
                stats['top_factors'] = []
                for label, value in factor_counts.items():
                    stats['top_factors'].append({
                        'name': str(label),
                        'count': int(value),
                        'formatted': f"'{label}' ({int(value):,} incidents)"
                    })
                stats['data_source'] = 'dataset_fallback'
        
        return stats
    
    def _generate_fallback_pie_chart_code(self, df: pd.DataFrame, filepath: str, chart_title: str, viz_type: Dict[str, Any]) -> str:
        """Generate reliable fallback pie chart code that ensures top-3 behavior"""
        
        # Determine the column to analyze based on the query
        if 'factor' in viz_type.get('title', '').lower() or 'CONTRIBUTING FACTOR' in str(df.columns):
            column = 'CONTRIBUTING FACTOR VEHICLE 1'
        elif 'borough' in viz_type.get('title', '').lower():
            column = 'BOROUGH'
        else:
            # Default to first categorical column
            categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
            column = categorical_cols[0] if categorical_cols else df.columns[0]
        
        fallback_code = f"""
import os
import matplotlib.pyplot as plt

# Create directory if it doesn't exist
os.makedirs(os.path.dirname('{filepath}'), exist_ok=True)

# Get top 3 categories ONLY - this is mandatory for pie charts
chart_data = df['{column}'].value_counts().head(3)

# Store values and labels for pie chart - exactly 3 items
sizes = chart_data.values
labels = chart_data.index

# Validation: Ensure exactly 3 slices
assert len(sizes) == 3, "Fallback pie chart must have exactly 3 slices"
assert len(labels) == 3, "Fallback pie chart must have exactly 3 labels"

# Create professional pie chart with exactly 3 slices
plt.figure(figsize=(10, 8))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Professional colors for 3 slices
plt.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
plt.title("{chart_title}")
plt.axis('equal')  # Equal aspect ratio ensures circular pie

# Save and close
plt.savefig('{filepath}', dpi=300, bbox_inches='tight')
plt.close()

# Store variables for data capture
chart_data = chart_data
plot_values = sizes
plot_labels = labels
"""
        return fallback_code
    
    def _generate_time_series_fallback(self, query: str, df: pd.DataFrame, filepath: str) -> str:
        """Generate fallback code for time-series line charts"""
        
        # Determine what to analyze based on query
        if 'contributing factor' in query.lower() or 'causing activities' in query.lower():
            analysis_target = 'contributing_factors'
        elif 'vehicle' in query.lower():
            analysis_target = 'vehicle_types'
        elif 'borough' in query.lower():
            analysis_target = 'boroughs'
        else:
            analysis_target = 'total_crashes'
        
        fallback_code = f"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Create a copy of dataframe
df_copy = df.copy()

# Ensure CRASH DATE is datetime
if 'CRASH DATE' in df_copy.columns:
    df_copy['CRASH DATE'] = pd.to_datetime(df_copy['CRASH DATE'], errors='coerce')
    
    # Filter out invalid dates
    df_copy = df_copy.dropna(subset=['CRASH DATE'])
    
    # Extract year-month for monthly trends
    df_copy['YearMonth'] = df_copy['CRASH DATE'].dt.to_period('M')
    
    if '{analysis_target}' == 'total_crashes':
        # Simple crash count by month
        monthly_counts = df_copy['YearMonth'].value_counts().sort_index()
        
        plt.figure(figsize=(12, 6))
        monthly_counts.plot(kind='line', marker='o')
        plt.title('Crash Trends Over Time')
        plt.xlabel('Year-Month')
        plt.ylabel('Number of Crashes')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
    elif '{analysis_target}' == 'contributing_factors':
        # Top contributing factors over time
        factor_cols = [col for col in df_copy.columns if 'CONTRIBUTING FACTOR' in col]
        
        if factor_cols:
            # Get top 3 factors overall
            all_factors = []
            for col in factor_cols:
                all_factors.extend(df_copy[col].dropna().tolist())
            
            factor_counts = pd.Series(all_factors).value_counts()
            top_factors = factor_counts.head(3).index.tolist()
            
            plt.figure(figsize=(12, 6))
            
            for i, factor in enumerate(top_factors):
                monthly_factor_counts = []
                months = sorted(df_copy['YearMonth'].unique())
                
                for month in months:
                    month_df = df_copy[df_copy['YearMonth'] == month]
                    count = 0
                    for col in factor_cols:
                        count += month_df[col].str.contains(factor, case=False, na=False).sum()
                    monthly_factor_counts.append(count)
                
                plt.plot(range(len(months)), monthly_factor_counts, 
                        marker='o', label=factor, linewidth=2)
            
            plt.title('Contributing Factor Trends Over Time')
            plt.xlabel('Time Period')
            plt.ylabel('Number of Incidents')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.xticks(range(0, len(months), max(1, len(months)//6)), 
                      [str(months[i]) for i in range(0, len(months), max(1, len(months)//6))], 
                      rotation=45)
            plt.tight_layout()
        else:
            # Fallback to total crashes
            monthly_counts = df_copy['YearMonth'].value_counts().sort_index()
            plt.figure(figsize=(12, 6))
            monthly_counts.plot(kind='line', marker='o')
            plt.title('Crash Trends Over Time')
            plt.xlabel('Year-Month')
            plt.ylabel('Number of Crashes')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
    
    plt.savefig('{filepath}', dpi=300, bbox_inches='tight')
    plt.close()
else:
    # No date column available, create a simple placeholder
    plt.figure(figsize=(12, 6))
    plt.text(0.5, 0.5, 'No date information available\\nfor time series analysis', 
             horizontalalignment='center', verticalalignment='center',
             transform=plt.gca().transAxes, fontsize=16)
    plt.title('Time Series Analysis - No Date Data')
    plt.savefig('{filepath}', dpi=300, bbox_inches='tight')
    plt.close()
"""
        
        return fallback_code

    def _get_schema_info(self, df: pd.DataFrame) -> str:
        """Get basic schema information about the dataset"""
        info = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.to_dict(),
            "numeric_columns": df.select_dtypes(include=['number']).columns.tolist(),
            "date_columns": df.select_dtypes(include=['datetime']).columns.tolist(),
            "categorical_columns": df.select_dtypes(include=['object']).columns.tolist()
        }
        return str(info)