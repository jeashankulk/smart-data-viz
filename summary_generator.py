"""
Privacy-Preserving Summary Generator
Generates insights from statistical patterns without exposing raw data
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from datetime import datetime


class PrivacySummaryGenerator:
    """Generate summaries using aggregated statistics only"""

    def __init__(self):
        self.summary_templates = self._build_summary_templates()

    def _build_summary_templates(self) -> Dict[str, List[str]]:
        """Build template patterns for different visualization types"""
        return {
            'bar_chart': [
                "The bar chart displays {chart_type} across {total_records:,} filtered records, showing the distribution of {main_metric}.",
                "This visualization compares {categories_count} different categories, highlighting patterns in {main_metric}.",
                "The chart reveals the relative performance across categories, with data from {total_records:,} records."
            ],
            'pie_chart': [
                "The pie chart shows the proportion breakdown across {categories_count} categories from {total_records:,} records.",
                "This visualization displays the percentage distribution of {main_metric}, revealing the relative share of each segment.",
                "The chart illustrates how the total is divided among {categories_count} different categories."
            ],
            'line_chart': [
                "The line chart tracks {main_metric} trends over time using {total_records:,} data points.",
                "This time series visualization shows the progression and patterns across the selected time period.",
                "The chart reveals temporal trends and variations in {main_metric} over the analyzed timeframe."
            ],
            'scatter_plot': [
                "The scatter plot examines the relationship between two variables across {total_records:,} data points.",
                "This visualization explores potential correlations and patterns between the selected metrics.",
                "The chart displays the distribution and clustering patterns in the data relationship."
            ],
            'map': [
                "The interactive map visualizes geographic distribution across {total_records:,} location points.",
                "This spatial visualization shows the density and patterns of data points across different areas.",
                "The map reveals geographic clustering and distribution patterns in the dataset."
            ],
            'table': [
                "The table displays {table_type} from {total_records:,} records, providing {analysis_focus} for {main_metric}.",
                "This tabular presentation shows {table_type} organized by {organization_method}, enabling detailed analysis of {main_metric}.",
                "The table provides a {view_type} view of the data with {categories_count} {entity_type}, highlighting key patterns in {main_metric}."
            ]
        }

    def generate_summary(self, query: str, viz_type: Dict[str, Any],
                        stats: Dict[str, Any], chart_data: Any = None) -> str:
        """Generate privacy-preserving summary from statistical patterns"""

        chart_type = viz_type.get('type', 'visualization')
        total_records = stats.get('total_records', 0)

        # Build context from query and viz type
        context = self._extract_context(query, viz_type, stats)

        # Get appropriate template
        templates = self.summary_templates.get(chart_type, self.summary_templates['bar_chart'])
        base_template = np.random.choice(templates)

        # Format template with context
        try:
            summary = base_template.format(
                chart_type=context['chart_description'],
                total_records=total_records,
                main_metric=context['main_metric'],
                categories_count=context.get('categories_count', 'multiple')
            )

            # Add insights based on statistical patterns
            insights = self._generate_insights(query, viz_type, stats, chart_data)
            if insights:
                summary += f" {insights}"

            return f"📊 Data Insights: {summary}"

        except (KeyError, ValueError) as e:
            # Fallback summary
            return f"📊 Data Insights: The {chart_type.replace('_', ' ')} displays patterns from {total_records:,} records, providing insights into the data distribution and relationships."

    def _extract_context(self, query: str, viz_type: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, str]:
        """Extract context information for summary generation"""

        # Determine main metric from query or viz_type
        main_metric = "data values"
        if viz_type.get('target_columns'):
            main_metric = viz_type['target_columns'][0]
        elif any(word in query.lower() for word in ['score', 'rating', 'performance']):
            main_metric = "performance metrics"
        elif any(word in query.lower() for word in ['count', 'number', 'frequency']):
            main_metric = "frequency counts"

        # Determine chart description
        chart_description = viz_type.get('type', 'chart').replace('_', ' ')
        if viz_type.get('group_by'):
            chart_description = f"{main_metric} by {viz_type['group_by'][0]}"

        # Count categories if available
        categories_count = 'multiple'
        if hasattr(stats.get('chart_data'), 'nunique'):
            categories_count = str(stats['chart_data'].nunique())
        elif isinstance(stats.get('top_categories'), list):
            categories_count = str(len(stats['top_categories']))

        # Table-specific context
        if viz_type.get('type') == 'table':
            return self._extract_table_context(query, viz_type, stats)

        return {
            'chart_description': chart_description,
            'main_metric': main_metric,
            'categories_count': categories_count
        }

    def _extract_table_context(self, query: str, viz_type: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, str]:
        """Extract table-specific context for better summaries"""
        query_lower = query.lower()

        # Determine table type based on query intent
        table_type = "structured data"
        analysis_focus = "comprehensive insights"
        organization_method = "systematic arrangement"
        view_type = "detailed"
        entity_type = "entries"

        # Detect table type from query patterns
        if any(word in query_lower for word in ['summary', 'stats', 'statistics', 'overview']):
            table_type = "summary statistics"
            analysis_focus = "statistical measures (mean, count, standard deviation)"
            organization_method = "descriptive statistics"
            view_type = "statistical overview"
            entity_type = "variables"
        elif any(word in query_lower for word in ['top', 'bottom', 'highest', 'lowest', 'best', 'worst']):
            table_type = "ranked results"
            analysis_focus = "performance rankings"
            organization_method = "sorted values"
            view_type = "ranking"
            entity_type = "ranked items"
        elif any(word in query_lower for word in ['by', 'group', 'per', 'each']):
            table_type = "grouped analysis"
            analysis_focus = "comparative insights by category"
            organization_method = "categorical grouping"
            view_type = "grouped comparison"
            entity_type = "categories"
        else:
            table_type = "sample data"
            analysis_focus = "representative examples"
            organization_method = "chronological order"
            view_type = "sample overview"
            entity_type = "records"

        # Determine main metric
        main_metric = "data patterns"
        if viz_type.get('target_columns'):
            col_name = viz_type['target_columns'][0]
            # Clean column name for display
            main_metric = col_name.replace('_', ' ').replace('-', ' ').title()
            # Handle specific patterns
            main_metric = main_metric.replace('Sat ', 'SAT ').replace('Avg', 'Average')
        elif any(word in query_lower for word in ['score', 'rating', 'performance']):
            main_metric = "performance metrics"
        elif any(word in query_lower for word in ['school', 'education']):
            main_metric = "educational performance"

        # Determine categories count
        categories_count = stats.get('categories_count', 'multiple')
        if isinstance(categories_count, (int, str)) and str(categories_count).isdigit():
            categories_count = str(categories_count)
        else:
            categories_count = 'several'

        return {
            'chart_description': table_type,
            'main_metric': main_metric,
            'categories_count': categories_count,
            'table_type': table_type,
            'analysis_focus': analysis_focus,
            'organization_method': organization_method,
            'view_type': view_type,
            'entity_type': entity_type
        }

    def _generate_insights(self, query: str, viz_type: Dict[str, Any],
                         stats: Dict[str, Any], chart_data: Any) -> str:
        """Generate specific insights based on patterns (privacy-preserving)"""

        insights = []

        # Time-based insights
        if any(word in query.lower() for word in ['time', 'trend', 'over', 'period']):
            insights.append("Key insights reveal temporal patterns and trends that can inform decision-making.")

        # Geographic insights
        if viz_type.get('type') == 'map' or any(word in query.lower() for word in ['location', 'area', 'region']):
            insights.append("The geographic distribution shows spatial clustering patterns that may indicate regional variations.")

        # Categorical insights
        if viz_type.get('type') in ['bar_chart', 'pie_chart']:
            insights.append("The categorical breakdown reveals which segments have the highest and lowest representation in the dataset.")

        # Performance insights
        if any(word in query.lower() for word in ['performance', 'score', 'rating', 'best', 'top']):
            insights.append("Performance patterns highlight areas of strength and potential improvement opportunities.")

        # Educational insights (for SAT-type data)
        if any(word in query.lower() for word in ['school', 'student', 'education', 'test']):
            insights.append("Educational performance patterns may inform policy decisions and resource allocation strategies.")

        return ' '.join(insights[:2])  # Limit to 2 insights for conciseness

    def generate_statistical_summary(self, df: pd.DataFrame, viz_type: Dict[str, Any]) -> Dict[str, Any]:
        """Generate statistical summary without exposing raw data"""

        stats = {
            'total_records': len(df),
            'data_source': 'aggregated_statistics'
        }

        # Add column-specific stats based on viz_type
        if viz_type.get('target_columns'):
            target_col = viz_type['target_columns'][0]
            if target_col in df.columns:
                if pd.api.types.is_numeric_dtype(df[target_col]):
                    # Numeric statistics (ranges, not actual values)
                    stats['value_range'] = {
                        'has_values': True,
                        'is_numeric': True,
                        'distribution': 'varied'  # Generic description
                    }
                else:
                    # Categorical statistics
                    unique_count = df[target_col].nunique()
                    stats['category_info'] = {
                        'unique_count': unique_count,
                        'is_categorical': True,
                        'diversity': 'high' if unique_count > 10 else 'moderate'
                    }

        # Group-by statistics
        if viz_type.get('group_by'):
            group_col = viz_type['group_by'][0]
            if group_col in df.columns:
                group_count = df[group_col].nunique()
                stats['grouping_info'] = {
                    'group_count': group_count,
                    'distribution': 'balanced' if group_count < 20 else 'diverse'
                }

        return stats