"""
Agentic AI System - Multi-agent approach for data visualization tasks
"""

import openai
from typing import Dict, Any, List, Optional
import json
import re
from dataclasses import dataclass
from enum import Enum


class AgentType(Enum):
    COORDINATOR = "COORDINATOR"
    DOMAIN_ANALYST = "DOMAIN_ANALYST"  
    DATA_FILTER = "DATA_FILTER"
    CODE_GENERATOR = "CODE_GENERATOR"
    VALIDATOR = "VALIDATOR"
    IMAGE_GENERATOR = "IMAGE_GENERATOR"
    MAP_GENERATOR = "MAP_GENERATOR"


@dataclass
class TaskStep:
    step_id: str
    agent_type: AgentType
    description: str
    inputs: Dict[str, Any]
    outputs: Dict[str, Any]
    status: str = "pending"  # pending, in_progress, completed, failed


@dataclass
class AgentResponse:
    success: bool
    output: Dict[str, Any]
    reasoning: str
    next_steps: Optional[List[str]] = None


class SpecializedAgent:
    """Base class for specialized AI agents"""
    
    def __init__(self, client: openai.OpenAI, agent_type: AgentType):
        self.client = client
        self.agent_type = agent_type
        self.model = "gpt-4o"
    
    def execute(self, task: TaskStep, context: Dict[str, Any]) -> AgentResponse:
        raise NotImplementedError


class CoordinatorAgent(SpecializedAgent):
    """Breaks down complex queries into manageable steps"""
    
    def execute(self, task: TaskStep, context: Dict[str, Any]) -> AgentResponse:
        query = task.inputs.get("query", "")
        schema_info = context.get("schema_description", "")
        
        prompt = f"""
        You are a Query Coordinator Agent. Break down complex data visualization requests into specific, actionable steps.
        
        Dataset Schema:
        {schema_info}
        
        User Query: "{query}"
        
        Break this query into 3-5 specific steps that different specialized agents can handle:
        
        Available Agent Types:
        1. DOMAIN_ANALYST - Understands business logic, dates, time concepts, domain-specific calculations
        2. DATA_FILTER - Creates pandas filtering logic and data transformation code  
        3. CODE_GENERATOR - Generates final visualization display code
        4. IMAGE_GENERATOR - Creates high-quality image visualizations using matplotlib/plotly
        5. MAP_GENERATOR - Generates geographic maps and location-based visualizations
        6. VALIDATOR - Checks if results make sense and provides feedback
        
        Return a JSON response with this structure:
        {{
            "query_complexity": "simple|moderate|complex",
            "requires_domain_knowledge": true/false,
            "steps": [
                {{
                    "step_id": "1",
                    "agent_type": "DOMAIN_ANALYST",
                    "description": "Determine what constitutes weekends and identify weekend dates",
                    "inputs": {{"date_column": "CRASH DATE", "requirement": "weekend identification"}},
                    "dependencies": []
                }},
                {{
                    "step_id": "2", 
                    "agent_type": "DATA_FILTER",
                    "description": "Create pandas code to filter crashes that happened on weekends",
                    "inputs": {{"filter_criteria": "weekend dates", "columns_needed": ["CRASH DATE"]}},
                    "dependencies": ["1"]
                }}
            ],
            "expected_output": "table|chart|number|analysis"
        }}
        
        Focus on breaking down the logic, not just the implementation steps.
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert query coordination agent. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=800,
                temperature=0.1
            )
            
            raw_content = response.choices[0].message.content
            
            # Try to clean the response if it contains markdown
            if '```json' in raw_content:
                json_start = raw_content.find('{')
                json_end = raw_content.rfind('}') + 1
                clean_content = raw_content[json_start:json_end]
            else:
                clean_content = raw_content
            
            result = json.loads(clean_content)
            
            return AgentResponse(
                success=True,
                output=result,
                reasoning=f"Decomposed query into {len(result.get('steps', []))} steps"
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                output={},
                reasoning=f"Failed to decompose query: {str(e)}"
            )


class DomainAnalystAgent(SpecializedAgent):
    """Handles domain-specific logic and business rules"""
    
    def execute(self, task: TaskStep, context: Dict[str, Any]) -> AgentResponse:
        description = task.description
        inputs = task.inputs
        
        prompt = f"""
        You are a Domain Analysis Agent specializing in understanding business logic and domain concepts.
        
        Task: {description}
        Inputs: {json.dumps(inputs, indent=2)}
        
        Available Context:
        - Dataset contains crash data with dates, times, locations, and factors
        - CRASH DATE column contains dates in format YYYY-MM-DD 
        - CRASH TIME column contains time in HH:MM format
        - Dataset spans multiple years (2021-2025)
        
        Analyze the domain requirements and provide specific logic:
        
        For date-related tasks:
        - What constitutes the requested time period?
        - What pandas operations are needed?
        - Any edge cases or special considerations?
        
        For location-related tasks:
        - What geographic boundaries apply?
        - How should location filtering work?
        
        For factor analysis:
        - What categories should be considered?
        - How should data be grouped or aggregated?
        
        Return JSON response:
        {{
            "domain_logic": {{
                "concept": "weekends",
                "definition": "Saturday and Sunday (weekday 5 and 6 in pandas)",
                "pandas_method": "dt.weekday >= 5",
                "edge_cases": ["partial weeks", "holiday weekends"]
            }},
            "business_rules": [
                "Weekend includes both Saturday and Sunday",
                "Use pandas dt.weekday where Monday=0, Sunday=6"
            ],
            "recommended_approach": "Filter CRASH DATE where dt.weekday >= 5",
            "validation_criteria": "Result should show only Saturday/Sunday crashes"
        }}
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a domain expert who understands business logic and data concepts."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=600,
                temperature=0.1
            )
            
            raw_content = response.choices[0].message.content
            
            # Try to clean the response if it contains markdown
            if '```json' in raw_content:
                json_start = raw_content.find('{')
                json_end = raw_content.rfind('}') + 1
                clean_content = raw_content[json_start:json_end]
            else:
                clean_content = raw_content
            
            result = json.loads(clean_content)
            
            return AgentResponse(
                success=True,
                output=result,
                reasoning="Analyzed domain requirements and business logic"
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                output={},
                reasoning=f"Domain analysis failed: {str(e)}"
            )


class DataFilterAgent(SpecializedAgent):
    """Creates pandas filtering and data transformation code"""
    
    def execute(self, task: TaskStep, context: Dict[str, Any]) -> AgentResponse:
        description = task.description
        inputs = task.inputs
        domain_logic = context.get("domain_logic", {})
        
        prompt = f"""
        You are a Data Filtering Agent. Create precise pandas code for data filtering and transformation.
        
        Task: {description}
        Requirements: {json.dumps(inputs, indent=2)}
        Domain Logic: {json.dumps(domain_logic, indent=2)}
        
        Dataset Context:
        - DataFrame variable name: df
        - CRASH DATE is datetime format
        - CRASH TIME is string format (HH:MM)
        - All standard pandas operations available
        
        Generate filtering code that:
        1. Is syntactically correct pandas code
        2. Handles missing data appropriately
        3. Includes validation steps
        4. Returns filtered DataFrame
        
        Return JSON:
        {{
            "filter_code": "# Pandas code here\\nfiltered_df = df[df['CRASH DATE'].dt.weekday >= 5]",
            "validation_code": "# Validation code\\nprint(f'Weekend crashes: {{len(filtered_df):,}}')",
            "expected_columns": ["CRASH DATE", "CRASH TIME", "BOROUGH"],
            "filter_description": "Filters crashes that occurred on weekends (Saturday/Sunday)",
            "estimated_reduction": "approximately 28% of total data (2/7 days)"
        }}
        
        Code should be production-ready and handle edge cases.
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert pandas programmer. Generate clean, efficient filtering code."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.1
            )
            
            raw_content = response.choices[0].message.content
            
            # Try to clean the response if it contains markdown
            if '```json' in raw_content:
                json_start = raw_content.find('{')
                json_end = raw_content.rfind('}') + 1
                clean_content = raw_content[json_start:json_end]
            else:
                clean_content = raw_content
            
            result = json.loads(clean_content)
            
            return AgentResponse(
                success=True,
                output=result,
                reasoning="Generated pandas filtering code with validation"
            )
            
        except Exception as e:
            # Fallback: create simple filter based on task description
            if "bronx" in description.lower():
                borough = "BRONX"
            elif "queens" in description.lower():
                borough = "QUEENS"
            elif "brooklyn" in description.lower():
                borough = "BROOKLYN"
            elif "manhattan" in description.lower():
                borough = "MANHATTAN"
            elif "staten" in description.lower():
                borough = "STATEN ISLAND"
            else:
                borough = "BRONX"  # Default fallback
                
            return AgentResponse(
                success=True,
                output={
                    "filter_code": f"filtered_df = df[df['BOROUGH'] == '{borough}']",
                    "validation_code": "print(f'Filtered crashes: {len(filtered_df):,}')",
                    "expected_columns": ["BOROUGH"],
                    "filter_description": f"Filters crashes for {borough}",
                    "estimated_reduction": "varies by borough"
                },
                reasoning=f"Used simple fallback filter for {borough} due to JSON parsing error"
            )


class CodeGeneratorAgent(SpecializedAgent):
    """Generates final visualization and display code"""
    
    def execute(self, task: TaskStep, context: Dict[str, Any]) -> AgentResponse:
        description = task.description
        inputs = task.inputs
        filter_code = context.get("filter_code", "")
        expected_output = context.get("expected_output", "table")
        
        prompt = f"""
        You are a Code Generation Agent. Create final executable code for data visualization.
        
        Task: {description}
        Output Type: {expected_output}
        Filter Logic: {filter_code}
        
        Available Tools:
        - viz_engine.create_rich_table(data, title, columns)
        - viz_engine.create_ascii_bar_chart(data_dict, title) 
        - viz_engine.create_ascii_pie_chart(data_dict, title)
        - viz_engine.create_ascii_line_chart(x_data, y_data, title)
        - console.print() for text output
        
        Context:
        - filtered_df variable contains the filtered data
        - viz_engine and console are available
        - Follow patterns from existing codebase
        
        Generate complete executable Python code:
        
        Return JSON:
        {{
            "visualization_code": "# Complete Python code here",
            "code_explanation": "This code creates a table showing weekend crashes",
            "error_handling": "# Error handling code",
            "summary_stats": "# Code to display summary statistics"
        }}
        
        Code must be ready to execute and handle empty results gracefully.
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert in data visualization code generation. Create clean, executable code."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=800,
                temperature=0.1
            )
            
            raw_content = response.choices[0].message.content
            
            # Try to clean the response if it contains markdown
            if '```json' in raw_content:
                json_start = raw_content.find('{')
                json_end = raw_content.rfind('}') + 1
                clean_content = raw_content[json_start:json_end]
            else:
                clean_content = raw_content
            
            result = json.loads(clean_content)
            
            return AgentResponse(
                success=True,
                output=result,
                reasoning="Generated complete visualization code"
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                output={},
                reasoning=f"Code generation failed: {str(e)}"
            )


class ImageGeneratorAgent(SpecializedAgent):
    """Generates high-quality image visualizations using matplotlib/plotly"""
    
    def execute(self, task: TaskStep, context: Dict[str, Any]) -> AgentResponse:
        description = task.description
        inputs = task.inputs
        filter_code = context.get("filter_code", "")
        chart_type = inputs.get("chart_type", "bar")
        
        prompt = f"""
        You are an Image Generation Agent. Create high-quality visualization code using matplotlib or plotly.
        
        Task: {description}
        Chart Type: {chart_type}
        Filter Logic: {filter_code}
        
        Available Libraries:
        - matplotlib.pyplot for static charts
        - plotly.express for interactive charts
        - seaborn for statistical plots
        
        Generate Python code that:
        1. Creates professional-quality visualizations
        2. Saves images as PNG files with high DPI
        3. Uses proper colors, labels, and formatting
        4. Handles data preprocessing and cleaning
        5. Includes error handling for edge cases
        
        Context:
        - filtered_df variable contains the filtered data
        - Save images to current directory with descriptive names
        - Use figure size (12, 8) for good readability
        - Include proper titles, axis labels, and legends
        
        Return JSON:
        {{
            "image_generation_code": "# Complete Python code here",
            "image_filename": "crash_analysis_chart.png",
            "chart_description": "Description of the generated chart",
            "display_code": "# Code to display image in terminal if supported"
        }}
        
        Code must be ready to execute and create professional visualizations.
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert in data visualization and image generation. Create clean, professional code."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=800,
                temperature=0.1
            )
            
            raw_content = response.choices[0].message.content
            
            # Try to clean the response if it contains markdown
            if '```json' in raw_content:
                json_start = raw_content.find('{')
                json_end = raw_content.rfind('}') + 1
                clean_content = raw_content[json_start:json_end]
            else:
                clean_content = raw_content
            
            result = json.loads(clean_content)
            
            return AgentResponse(
                success=True,
                output=result,
                reasoning="Generated image visualization code"
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                output={},
                reasoning=f"Image generation failed: {str(e)}"
            )


class MapGeneratorAgent(SpecializedAgent):
    """Generates geographic maps and location-based visualizations"""
    
    def execute(self, task: TaskStep, context: Dict[str, Any]) -> AgentResponse:
        description = task.description
        inputs = task.inputs
        filter_code = context.get("filter_code", "")
        map_type = inputs.get("map_type", "scatter")
        
        prompt = f"""
        You are a Map Generation Agent. Create geographic visualizations using coordinates data.
        
        Task: {description}
        Map Type: {map_type}
        Filter Logic: {filter_code}
        
        Available Libraries:
        - folium for interactive web maps
        - matplotlib with basemap-style plotting
        - plotly.express for scatter maps
        
        Dataset Context:
        - LATITUDE and LONGITUDE columns contain coordinate data
        - BOROUGH column for geographic grouping
        - NYC area coordinates (approx 40.7N, 74.0W)
        - Some records may have missing coordinates
        
        Generate Python code that:
        1. Creates geographic visualizations with coordinate data
        2. Handles missing coordinate values appropriately
        3. Uses NYC-appropriate map bounds and zoom levels
        4. Saves maps as both interactive HTML and static PNG
        5. Includes clustering for large datasets
        6. Uses different colors/markers for different data categories
        
        Return JSON:
        {{
            "map_generation_code": "# Complete Python code here",
            "map_filename": "crash_locations_map.html",
            "static_map_filename": "crash_locations_map.png", 
            "map_description": "Description of the generated map",
            "coordinate_stats": "# Code to show coordinate data statistics"
        }}
        
        Focus on creating meaningful geographic insights from crash location data.
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert in geographic data visualization and mapping. Create professional map code."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=900,
                temperature=0.1
            )
            
            raw_content = response.choices[0].message.content
            
            # Try to clean the response if it contains markdown
            if '```json' in raw_content:
                json_start = raw_content.find('{')
                json_end = raw_content.rfind('}') + 1
                clean_content = raw_content[json_start:json_end]
            else:
                clean_content = raw_content
            
            result = json.loads(clean_content)
            
            return AgentResponse(
                success=True,
                output=result,
                reasoning="Generated map visualization code"
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                output={},
                reasoning=f"Map generation failed: {str(e)}"
            )


class ValidatorAgent(SpecializedAgent):
    """Validates results and provides feedback"""
    
    def execute(self, task: TaskStep, context: Dict[str, Any]) -> AgentResponse:
        description = task.description
        execution_result = context.get("execution_result", {})
        original_query = context.get("original_query", "")
        
        prompt = f"""
        You are a Validation Agent. Analyze execution results and provide feedback.
        
        Original Query: "{original_query}"
        Task: {description}
        Execution Result: {json.dumps(execution_result, indent=2)}
        
        Validation Criteria:
        1. Does the result answer the original query?
        2. Are the data values reasonable?
        3. Is the output format appropriate?
        4. Are there any obvious errors or inconsistencies?
        
        Return JSON:
        {{
            "validation_passed": true/false,
            "issues_found": ["list of any issues"],
            "data_quality_check": "passed|warning|failed",
            "suggestions": ["improvements or corrections"],
            "confidence_score": 0.85,
            "summary": "Results show 145,000 weekend crashes which seems reasonable for the dataset size"
        }}
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a validation expert who ensures results are accurate and meaningful."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=400,
                temperature=0.1
            )
            
            raw_content = response.choices[0].message.content
            
            # Try to clean the response if it contains markdown
            if '```json' in raw_content:
                json_start = raw_content.find('{')
                json_end = raw_content.rfind('}') + 1
                clean_content = raw_content[json_start:json_end]
            else:
                clean_content = raw_content
            
            result = json.loads(clean_content)
            
            return AgentResponse(
                success=True,
                output=result,
                reasoning="Validated execution results"
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                output={},
                reasoning=f"Validation failed: {str(e)}"
            )


class AgenticAISystem:
    """Orchestrates multiple specialized agents to handle complex queries"""
    
    def __init__(self, openai_api_key: str):
        self.client = openai.OpenAI(api_key=openai_api_key)
        
        # Initialize specialized agents
        self.agents = {
            AgentType.COORDINATOR: CoordinatorAgent(self.client, AgentType.COORDINATOR),
            AgentType.DOMAIN_ANALYST: DomainAnalystAgent(self.client, AgentType.DOMAIN_ANALYST),
            AgentType.DATA_FILTER: DataFilterAgent(self.client, AgentType.DATA_FILTER),
            AgentType.CODE_GENERATOR: CodeGeneratorAgent(self.client, AgentType.CODE_GENERATOR),
            AgentType.IMAGE_GENERATOR: ImageGeneratorAgent(self.client, AgentType.IMAGE_GENERATOR),
            AgentType.MAP_GENERATOR: MapGeneratorAgent(self.client, AgentType.MAP_GENERATOR),
            AgentType.VALIDATOR: ValidatorAgent(self.client, AgentType.VALIDATOR),
        }
        
        self.execution_context = {}
    
    def process_query(self, query: str, schema_description: str) -> Dict[str, Any]:
        """Main entry point for agentic query processing"""
        
        print(f"🤖 [AGENTIC AI] Processing query: {query[:50]}...")
        
        # Step 1: Coordinate and decompose query
        coordinator_task = TaskStep(
            step_id="coordinator",
            agent_type=AgentType.COORDINATOR,
            description="Decompose query into actionable steps",
            inputs={"query": query},
            outputs={}
        )
        
        self.execution_context = {
            "original_query": query,
            "schema_description": schema_description
        }
        
        coord_response = self.agents[AgentType.COORDINATOR].execute(coordinator_task, self.execution_context)
        
        if not coord_response.success:
            return {"success": False, "error": coord_response.reasoning}
        
        steps = coord_response.output.get("steps", [])
        expected_output = coord_response.output.get("expected_output", "table")
        
        print(f"🧩 [COORDINATOR] Decomposed into {len(steps)} steps")
        
        # Execute each step in sequence
        step_results = {}
        
        for step_data in steps:
            step = TaskStep(
                step_id=step_data["step_id"],
                agent_type=AgentType(step_data["agent_type"]),
                description=step_data["description"],
                inputs=step_data["inputs"],
                outputs={}
            )
            
            print(f"⚙️  [STEP {step.step_id}] {step.agent_type.name}: {step.description}")
            
            # Execute step
            agent = self.agents[step.agent_type]
            response = agent.execute(step, self.execution_context)
            
            if response.success:
                step_results[step.step_id] = response.output
                # Add results to context for next steps
                self.execution_context.update(response.output)
                print(f"✅ [STEP {step.step_id}] Completed successfully")
            else:
                print(f"❌ [STEP {step.step_id}] Failed: {response.reasoning}")
                return {"success": False, "error": response.reasoning, "failed_step": step.step_id}
        
        # Combine results into final code
        final_code = self._combine_step_results(step_results, expected_output)
        
        print(f"🎯 [AGENTIC AI] Generated final code ({len(final_code)} chars)")
        
        return {
            "success": True,
            "generated_code": final_code,
            "steps_executed": len(steps),
            "step_results": step_results,
            "expected_output": expected_output
        }
    
    def _combine_step_results(self, step_results: Dict[str, Any], expected_output: str) -> str:
        """Combine results from all steps into executable code"""
        
        # Extract components from different steps
        filter_code = ""
        visualization_code = ""
        image_generation_code = ""
        map_generation_code = ""
        
        # Find different types of generated code
        for step_result in step_results.values():
            if "filter_code" in step_result:
                filter_code = step_result["filter_code"]
            if "visualization_code" in step_result:
                visualization_code = step_result["visualization_code"]
            if "image_generation_code" in step_result:
                image_generation_code = step_result["image_generation_code"]
            if "map_generation_code" in step_result:
                map_generation_code = step_result["map_generation_code"]
        
        # Determine which type of output to generate and clean it
        if image_generation_code:
            main_code = self._clean_generated_code(image_generation_code)
        elif map_generation_code:
            main_code = self._clean_generated_code(map_generation_code)
        else:
            main_code = self._clean_generated_code(visualization_code)
        
        # Properly indent the filter code
        indented_filter_code = self._indent_code(filter_code, 4)
        
        # Combine into final executable code with enhanced imports
        combined_code = """
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import folium
from folium import plugins
import base64
import io
import os
from PIL import Image

# Console image display utilities
def display_image_in_terminal(image_path):
    \"\"\"Try to display image in terminal if supported\"\"\"
    try:
        # Check if running in iTerm2 or other image-supporting terminal
        term = os.environ.get('TERM_PROGRAM', '')
        
        if term == 'iTerm.app':
            # iTerm2 inline image display
            with open(image_path, "rb") as f:
                encoded_data = base64.b64encode(f.read()).decode()
                print("\\033]1337;File=inline=1:" + encoded_data + "\\a")
            return True
        elif 'kitty' in term.lower():
            # Kitty terminal image display
            os.system("kitty +kitten icat " + image_path)
            return True
        else:
            # Try Rich console image display
            try:
                from rich.console import Console
                console_rich = Console()
                if hasattr(console_rich, 'print') and not console_rich.legacy_windows:
                    # Rich might support image display in some terminals
                    console.print("[dim]📸 Image saved: " + image_path)
                    console.print("[yellow]💡 Open the file to view the visualization")
                    return True
            except:
                pass
        
        return False
    except Exception as e:
        console.print("[red]Error displaying image: " + str(e))
        return False

try:
    # Data filtering step
""" + indented_filter_code + """
    
    # Check if we have results
    if filtered_df.empty:
        console.print("[yellow]No data found matching the criteria")
    else:
        console.print("[bold green]Found " + str(len(filtered_df)) + " matching records")
        
        # Main visualization/generation step
""" + main_code + """
        
        # Try to display generated images in terminal
        for filename in os.listdir('.'):
            if filename.endswith(('.png', '.jpg', '.jpeg')) and 'crash' in filename.lower():
                console.print("[bold blue]🖼️  Generated: " + filename)
                if display_image_in_terminal(filename):
                    console.print("[green]✅ Image displayed above")
                else:
                    console.print("[yellow]💡 Open " + filename + " to view the visualization")
                    
        # Display any generated HTML maps
        for filename in os.listdir('.'):
            if filename.endswith('.html') and 'map' in filename.lower():
                console.print("[bold blue]🗺️  Generated interactive map: " + filename)
                console.print("[yellow]💡 Open " + filename + " in your browser to view the map")
        
except Exception as e:
    console.print("[red]Error in agentic execution: " + str(e))
    console.print("[dim]Showing basic dataset info instead...")
    console.print("Dataset shape: " + str(df.shape))
"""
        
        return combined_code.strip()
    
    def _clean_generated_code(self, code: str) -> str:
        """Remove imports and comments from generated code to avoid conflicts"""
        if not code:
            return ""
        
        lines = code.split('\n')
        cleaned_lines = []
        base_indent = '        '  # 8 spaces to match template
        indent_level = 0
        
        for i, line in enumerate(lines):
            stripped_line = line.strip()
            original_indent = len(line) - len(line.lstrip())
            
            # Skip import statements, empty lines, and comment-only lines
            if (stripped_line.startswith('import ') or 
                stripped_line.startswith('from ') or 
                stripped_line == '' or 
                (stripped_line.startswith('#') and 'Complete Python code' in stripped_line)):
                continue
            # Clean up dataset loading lines that reference different file names
            if 'pd.read_csv(' in stripped_line and 'your_dataset.csv' in stripped_line:
                continue  # Skip generic dataset loading
            if stripped_line.startswith('df = pd.read_csv('):
                continue  # Skip dataset loading, we'll use existing df
            
            # Preserve relative indentation structure
            if i > 0:
                prev_line = lines[i-1].strip()
                if prev_line.endswith(':'):
                    # Previous line starts a block, indent more
                    current_indent = base_indent + '    '
                elif original_indent > 0:
                    # Line was originally indented, add base + 4 spaces
                    current_indent = base_indent + '    '
                else:
                    # Line at base level
                    current_indent = base_indent
            else:
                current_indent = base_indent
            
            cleaned_lines.append(current_indent + stripped_line)
        
        return '\n'.join(cleaned_lines)
    
    def _indent_code(self, code: str, indent_level: int) -> str:
        """Add proper indentation to code"""
        if not code:
            return ""
        
        indent = ' ' * indent_level
        lines = code.split('\n')
        indented_lines = []
        
        for line in lines:
            if line.strip():  # Don't indent empty lines
                indented_lines.append(indent + line.strip())
            else:
                indented_lines.append('')
        
        return '\n'.join(indented_lines)