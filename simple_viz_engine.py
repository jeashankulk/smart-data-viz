"""
Simple Visualization Engine - Text and table display only
No inline charts - all visualizations go to files
"""

import pandas as pd
from typing import List, Dict, Any, Union
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text


class SimpleVizEngine:
    """Engine for text-based data display and summaries"""
    
    def __init__(self, console: Console):
        self.console = console
    
    def create_rich_table(self, data: List[Dict], title: str = "Data Table", columns: List[str] = None):
        """Create a Rich table for data display"""
        try:
            if not data:
                self.console.print("[yellow]No data to display")
                return
            
            # Use provided columns or infer from first row
            if columns is None:
                columns = list(data[0].keys()) if data else []
            
            # Limit columns for readability
            if len(columns) > 6:
                columns = columns[:6]
                self.console.print(f"[dim]Showing first 6 columns of {len(list(data[0].keys()) if data else [])} total")
            
            table = Table(title=title, show_header=True, header_style="bold blue")
            
            # Add columns
            for col in columns:
                table.add_column(col, style="cyan", no_wrap=True)
            
            # Add rows (limit to 15 for readability)
            displayed_rows = 0
            for row in data:
                if displayed_rows >= 15:
                    break
                
                row_values = []
                for col in columns:
                    value = str(row.get(col, 'N/A'))
                    # Truncate long values
                    if len(value) > 12:
                        value = value[:12] + "..."
                    row_values.append(value)
                
                table.add_row(*row_values)
                displayed_rows += 1
            
            self.console.print(table)
            
            if len(data) > 15:
                self.console.print(f"[dim]Showing 15 of {len(data)} total rows")
            
        except Exception as e:
            self.console.print(f"[red]Error creating table: {e}")
    
    def display_summary(self, data: pd.DataFrame, title: str = "Data Summary"):
        """Display basic data summary"""
        try:
            summary_text = Text()
            summary_text.append(f"📊 {title}\n", style="bold blue")
            summary_text.append(f"Shape: {data.shape[0]:,} rows × {data.shape[1]} columns\n", style="cyan")
            
            # Show basic info
            if not data.empty:
                summary_text.append(f"Memory usage: {data.memory_usage(deep=True).sum() / 1024**2:.1f} MB\n", style="dim")
                
                # Show column types
                numeric_cols = data.select_dtypes(include=['number']).columns.tolist()
                if numeric_cols:
                    summary_text.append(f"Numeric columns: {len(numeric_cols)}\n", style="green")
                
                text_cols = data.select_dtypes(include=['object']).columns.tolist()
                if text_cols:
                    summary_text.append(f"Text columns: {len(text_cols)}\n", style="yellow")
                
                date_cols = data.select_dtypes(include=['datetime']).columns.tolist()
                if date_cols:
                    summary_text.append(f"Date columns: {len(date_cols)}\n", style="magenta")
            
            panel = Panel(summary_text, border_style="blue")
            self.console.print(panel)
            
        except Exception as e:
            self.console.print(f"[red]Error displaying summary: {e}")
    
    def display_statistics(self, data: Union[pd.Series, List, tuple], title: str = "Statistics"):
        """Display basic statistics for numeric data"""
        try:
            if isinstance(data, (list, tuple)):
                data = pd.Series(data)
            
            if data.empty:
                self.console.print("[yellow]No data for statistics")
                return
            
            # Only show stats for numeric data
            if not pd.api.types.is_numeric_dtype(data):
                self.console.print(f"[yellow]{title}: Non-numeric data - showing count only")
                self.console.print(f"[cyan]Count: {len(data):,}")
                return
            
            stats_text = Text()
            stats_text.append(f"📈 {title}\n", style="bold blue")
            stats_text.append(f"Count: {len(data):,}\n", style="cyan")
            stats_text.append(f"Mean: {data.mean():.2f}\n", style="green")
            stats_text.append(f"Median: {data.median():.2f}\n", style="green")
            stats_text.append(f"Std Dev: {data.std():.2f}\n", style="yellow")
            stats_text.append(f"Min: {data.min():.2f}\n", style="red")
            stats_text.append(f"Max: {data.max():.2f}\n", style="red")
            
            panel = Panel(stats_text, border_style="green")
            self.console.print(panel)
            
        except Exception as e:
            self.console.print(f"[red]Error displaying statistics: {e}")
    
    def display_value_counts(self, data: pd.Series, title: str = "Value Counts", top_n: int = 10):
        """Display value counts for categorical data"""
        try:
            if data.empty:
                self.console.print("[yellow]No data for value counts")
                return
            
            value_counts = data.value_counts().head(top_n)
            
            self.console.print(f"[bold blue]📊 {title} (Top {len(value_counts)})")
            
            for value, count in value_counts.items():
                percentage = (count / len(data)) * 100
                self.console.print(f"[cyan]{str(value)[:30]:<30} [green]{count:>8,} [yellow]({percentage:>5.1f}%)")
            
            if len(data.value_counts()) > top_n:
                self.console.print(f"[dim]... and {len(data.value_counts()) - top_n} more values")
            
        except Exception as e:
            self.console.print(f"[red]Error displaying value counts: {e}")