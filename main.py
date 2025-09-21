#!/usr/bin/env python3
"""
Universal AI Data Visualization Chatbot
A chatbot that generates and executes data visualization code in the console using GPT-4.
"""

import os
import sys
import shutil
from typing import Optional
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.prompt import Prompt

from ai_generator import AICodeGenerator
from data_processor import DataProcessor
from code_executor import CodeExecutor
from simple_viz_engine import SimpleVizEngine
from smart_viz_generator import SmartVizGenerator

# Load environment variables
load_dotenv()


class UniversalDataChatbot:
    """Main chatbot class that orchestrates AI-powered data visualization"""
    
    def __init__(self, csv_path: str, openai_api_key: str):
        # Get actual terminal width to force Rich to use full console width
        try:
            terminal_size = shutil.get_terminal_size()
            actual_width = terminal_size.columns
            actual_height = terminal_size.lines
            
            # Force Rich to use the actual terminal dimensions
            self.console = Console(
                width=actual_width,
                height=actual_height,
                force_terminal=True,
                legacy_windows=False
            )
            
            
        except Exception as e:
            print(f"Warning: Could not detect terminal size ({e}), using default console")
            self.console = Console()
            
        self.csv_path = csv_path
        self.openai_api_key = openai_api_key
        
        # Initialize components
        self.data_processor = DataProcessor(csv_path)
        self.ai_generator = AICodeGenerator(openai_api_key)
        self.code_executor = CodeExecutor()
        self.viz_engine = SimpleVizEngine(self.console)
        self.smart_viz = SmartVizGenerator(openai_api_key)
        
        # Initialize conversation history
        self.conversation_history = []
    
    def display_welcome(self):
        """Display welcome message and available capabilities"""
        welcome_text = Text()
        welcome_text.append("🤖 Universal AI Data Visualization Chatbot\n", style="bold blue")
        welcome_text.append("Powered by GPT-4 • Console Visualizations • Universal CSV Support\n", style="dim")
        welcome_text.append(f"📊 Dataset: {self.csv_path}\n", style="green")
        welcome_text.append(f"📈 Records: {len(self.data_processor.df)}\n", style="green")
        
        panel = Panel(welcome_text, title="Welcome", border_style="blue")
        self.console.print(panel)
        
        # Display data overview
        self.display_data_overview()
        
        # Display example queries
        self.display_examples()
    
    def display_data_overview(self):
        """Display overview of the loaded dataset"""
        overview = self.data_processor.get_data_overview()
        
        overview_text = Text()
        overview_text.append("📋 Dataset Overview:\n", style="bold")
        overview_text.append(f"Columns: {', '.join(overview['columns'])}\n", style="dim")
        overview_text.append(f"Numeric columns: {', '.join(overview['numeric_columns'])}\n", style="cyan")
        overview_text.append(f"Date columns: {', '.join(overview['date_columns'])}\n", style="yellow")
        
        panel = Panel(overview_text, title="Data Schema", border_style="green")
        self.console.print(panel)
    
    def display_examples(self):
        """Display example queries users can try"""
        examples = [
            "Show me a bar chart of the top 10 values in column X",
            "Create a line chart showing trends over time", 
            "Display a table with summary statistics",
            "Generate a pie chart of categories",
            "Show me correlations between numeric columns",
            "Create a histogram of column Y",
            "Display the top 20 records sorted by column Z"
        ]
        
        example_text = Text()
        example_text.append("💡 Example Queries:\n", style="bold yellow")
        for i, example in enumerate(examples, 1):
            example_text.append(f"{i}. {example}\n", style="dim")
        
        panel = Panel(example_text, title="Try These Queries", border_style="yellow")
        self.console.print(panel)
    
    def display_thinking(self, query: str):
        """Display AI's thought process with visual feedback"""
        
        # Step 1: Query analysis with thinking indicator
        with self.console.status(f"[bold blue]🧠 Analyzing query: '{query[:40]}...'", spinner="dots"):
            import time
            time.sleep(0.5)  # Brief pause for visual feedback
            analysis = self.ai_generator.analyze_query(query, self.data_processor.get_schema_description())
        
        # Step 2: Show what we understood
        self.console.print(f"[bold blue]✓ Query understood", style="bold blue")
        self.console.print(f"[dim]→ Looking for: {analysis.get('visualization_type', 'data visualization')}")
        
        return analysis
    
    def process_query(self, query: str):
        """Process user query and generate visualization"""
        try:
            # Check if this should use Smart Viz Generator (for all visualizations)
            query_lower = query.lower()
            use_smart_viz = any(keyword in query_lower for keyword in [
                'create', 'generate', 'save', 'export', 'chart', 'plot', 'graph',
                'map', 'histogram', 'visualization', 'visualize'
            ])
            
            # Also detect visualization intent from "show" + visualization terms
            if 'show' in query_lower and any(viz_word in query_lower for viz_word in [
                'chart', 'plot', 'graph', 'map', 'visualization'
            ]):
                use_smart_viz = True
            
            if use_smart_viz:
                # Use Smart Visualization Generator (like PandasAI)
                self.console.print("[bold blue]🎨 Using Smart Visualization Generator...", style="bold blue")
                
                with self.console.status("[bold green]🔧 Generating smart visualization...", spinner="dots"):
                    import time
                    time.sleep(0.3)  # Brief pause for visual feedback
                    result = self.smart_viz.chat(query, self.data_processor.df, self.console)
                
                self.console.print(f"[bold green]✓ {result}", style="bold green")
                self.console.print("[dim]" + "─" * 50)  # Nice separator after visualization
                
            else:
                # Use existing agentic system for console visualizations
                # Display AI's thought process
                analysis = self.display_thinking(query)
                
                # Step 3: Generate code with thinking indicator
                with self.console.status("[bold green]🔧 Generating visualization code...", spinner="dots"):
                    import time
                    time.sleep(0.3)  # Brief pause for visual feedback
                    generated_code = self.ai_generator.generate_visualization_code(
                        query, 
                        self.data_processor.get_schema_description(),
                        analysis
                    )
                
                self.console.print("[bold green]✓ Code generated", style="bold green")
                
                # Step 4: Show processing status
                with self.console.status("[bold yellow]📊 Processing data...", spinner="dots"):
                    import time
                    time.sleep(0.3)  # Brief pause for visual feedback
                
                self.console.print("[bold green]✓ Data ready - generating visualization...", style="bold green")
                
                # Execute the code outside of status context so visualization displays properly
                result = self.code_executor.execute_code(
                    generated_code, 
                    self.data_processor.df,
                    self.viz_engine,
                    self.console
                )
                
                # Step 5: Show completion status
                if result['success']:
                    self.console.print("\n[bold green]✓ Visualization complete!", style="bold green")
                    self.console.print("[dim]" + "─" * 50)  # Nice separator after visualization
                else:
                    self.console.print("[bold red]✗ Processing failed", style="bold red")
                    self.console.print(f"[dim]Error: {result['error']}")
                    self.console.print("[dim]💡 Try rephrasing your question or use 'help' for examples.")
                    
                    # For debugging, let's also show the generated code when there's an error
                    if hasattr(self, '_debug_mode'):
                        self.console.print(f"[dim]Generated code:\n{generated_code}")
            
            # Store in conversation history
            conversation_entry = {'query': query}
            
            # Add analysis and code if they exist (from traditional mode)
            if 'analysis' in locals():
                conversation_entry['analysis'] = analysis
            if 'generated_code' in locals():
                conversation_entry['code'] = generated_code
                
            self.conversation_history.append(conversation_entry)
            
        except Exception as e:
            self.console.print(f"[bold red]❌ Unexpected error: {str(e)}")
    
    def run(self):
        """Main chatbot loop"""
        try:
            self.display_welcome()
            
            self.console.print("\n[bold]💬 Chat with your data! Type 'quit' to exit.\n")
            
            while True:
                try:
                    query = Prompt.ask("[bold blue]Your question", console=self.console).strip()
                    
                    if not query:
                        self.console.print("[dim]Please enter a question or 'quit' to exit.")
                        continue
                    
                    if query.lower() in ['quit', 'exit', 'q']:
                        self.console.print("[bold blue]👋 Goodbye!")
                        break
                    
                    if query.lower() in ['help', 'examples']:
                        self.display_examples()
                        continue
                    
                    if query.lower() == 'schema':
                        self.display_data_overview()
                        continue
                    
                    # Process the query
                    self.process_query(query)
                    
                    self.console.print("\n" + "="*80 + "\n")
                    
                except KeyboardInterrupt:
                    self.console.print("\n\n[bold blue]👋 Goodbye!")
                    break
                except EOFError:
                    self.console.print("\n\n[bold blue]👋 Goodbye!")
                    break
                except Exception as e:
                    self.console.print(f"[bold red]❌ Error processing query: {str(e)}")
                    self.console.print("[dim]Please try again with a different query.")
        
        except Exception as e:
            self.console.print(f"[bold red]❌ Error initializing chatbot: {str(e)}")


def main():
    """Main function"""
    console = Console()
    
    # Get configuration
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        console.print("[bold red]❌ Please set your OPENAI_API_KEY environment variable")
        console.print("You can get an API key from: https://platform.openai.com/api-keys")
        return
    
    # Check for persistent dataset first
    csv_path = "Data.csv"  # Default fallback
    try:
        if os.path.exists("dataset_info.json"):
            import json
            with open("dataset_info.json", 'r') as f:
                dataset_info = json.load(f)
            persistent_csv = dataset_info.get('filename')
            if persistent_csv and os.path.exists(persistent_csv):
                csv_path = persistent_csv
                console.print(f"[yellow]📁 Using persistent dataset: {persistent_csv}")
    except Exception as e:
        console.print(f"[yellow]Warning: Could not load dataset info: {e}")
    
    # Command line argument overrides persistent dataset
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    
    if not os.path.exists(csv_path):
        console.print(f"[bold red]❌ CSV file not found: {csv_path}")
        console.print("Usage: python main.py [csv_file_path]")
        return
    
    # Initialize and run chatbot
    try:
        chatbot = UniversalDataChatbot(csv_path, openai_api_key)
        chatbot.run()
    except Exception as e:
        console.print(f"[bold red]❌ Failed to initialize chatbot: {str(e)}")


if __name__ == "__main__":
    main()