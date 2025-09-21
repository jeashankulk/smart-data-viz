"""
Intelligent Query Processor - Advanced NLP for data queries
Handles natural language processing and semantic understanding
"""

import re
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from difflib import SequenceMatcher
from dataclasses import dataclass


@dataclass
class QueryIntent:
    """Structured representation of user query intent"""
    chart_type: str
    target_columns: List[str]
    filters: List[Dict[str, Any]]
    aggregations: List[str]
    time_range: Optional[str]
    limit: Optional[int]
    group_by: List[str]
    confidence: float


class QueryProcessor:
    """Advanced query processor with NLP capabilities"""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.columns = list(df.columns)
        self.column_aliases = self._build_column_aliases()
        self.chart_keywords = self._build_chart_keywords()
        self.operation_keywords = self._build_operation_keywords()

    def _build_column_aliases(self) -> Dict[str, List[str]]:
        """Build semantic aliases for columns"""
        aliases = {}

        for col in self.columns:
            col_lower = col.lower()
            aliases[col] = [col, col_lower]

            # Add semantic aliases based on common patterns
            if any(word in col_lower for word in ['score', 'grade', 'rating']):
                aliases[col].extend(['score', 'grade', 'rating', 'performance'])

            if any(word in col_lower for word in ['name', 'title']):
                aliases[col].extend(['name', 'title', 'label'])

            if any(word in col_lower for word in ['count', 'number', 'num']):
                aliases[col].extend(['count', 'number', 'total', 'amount'])

            if any(word in col_lower for word in ['date', 'time']):
                aliases[col].extend(['date', 'time', 'when', 'period'])

            if any(word in col_lower for word in ['location', 'address', 'place']):
                aliases[col].extend(['location', 'place', 'where', 'address'])

            if any(word in col_lower for word in ['borough', 'district', 'area']):
                aliases[col].extend(['borough', 'district', 'area', 'region'])

            if any(word in col_lower for word in ['school', 'institution']):
                aliases[col].extend(['school', 'institution', 'organization'])

            # Subject-specific aliases for SAT/education data
            if 'reading' in col_lower:
                aliases[col].extend(['reading', 'literacy', 'verbal'])
            if 'math' in col_lower:
                aliases[col].extend(['math', 'mathematics', 'numerical'])
            if 'writing' in col_lower:
                aliases[col].extend(['writing', 'composition', 'essay'])

        return aliases

    def _build_chart_keywords(self) -> Dict[str, List[str]]:
        """Define keywords for different chart types"""
        return {
            'bar_chart': ['bar', 'column', 'compare', 'comparison', 'versus', 'vs', 'by'],
            'pie_chart': ['pie', 'distribution', 'breakdown', 'proportion', 'percentage'],
            'line_chart': ['line', 'trend', 'over time', 'time series', 'change', 'progress'],
            'scatter_plot': ['scatter', 'correlation', 'relationship', 'versus', 'against'],
            'histogram': ['histogram', 'frequency', 'bins', 'distribution'],
            'map': ['map', 'geographic', 'location', 'spatial', 'where'],
            'table': ['table', 'list', 'show', 'display', 'rows']
        }

    def _build_operation_keywords(self) -> Dict[str, List[str]]:
        """Define keywords for different operations"""
        return {
            'filter': ['where', 'with', 'having', 'only', 'filter', 'include', 'exclude'],
            'aggregate': ['average', 'mean', 'sum', 'total', 'count', 'max', 'min', 'median'],
            'group': ['by', 'group', 'grouped', 'per', 'each'],
            'sort': ['top', 'bottom', 'highest', 'lowest', 'best', 'worst', 'sort'],
            'limit': ['top', 'first', 'last', 'limit', 'only']
        }

    def parse_query(self, query: str) -> QueryIntent:
        """Parse natural language query into structured intent"""
        query = query.lower().strip()

        # Extract chart type
        chart_type = self._extract_chart_type(query)

        # Extract target columns
        target_columns = self._extract_columns(query)

        # Extract filters
        filters = self._extract_filters(query)

        # Extract aggregations
        aggregations = self._extract_aggregations(query)

        # Extract grouping
        group_by = self._extract_grouping(query)

        # Extract limits
        limit = self._extract_limit(query)

        # Calculate confidence
        confidence = self._calculate_confidence(query, chart_type, target_columns)

        return QueryIntent(
            chart_type=chart_type,
            target_columns=target_columns,
            filters=filters,
            aggregations=aggregations,
            time_range=None,
            limit=limit,
            group_by=group_by,
            confidence=confidence
        )

    def _extract_chart_type(self, query: str) -> str:
        """Extract the intended chart type from query"""
        scores = {}

        for chart_type, keywords in self.chart_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in query:
                    score += 1
            scores[chart_type] = score

        # Return chart type with highest score, default to bar_chart
        if max(scores.values()) > 0:
            return max(scores, key=scores.get)
        else:
            # Smart defaults based on query content
            if any(word in query for word in ['show', 'list', 'table', 'rows']):
                return 'table'
            elif any(word in query for word in ['map', 'location', 'where']):
                return 'map'
            else:
                return 'bar_chart'

    def _extract_columns(self, query: str) -> List[str]:
        """Extract relevant columns from query using fuzzy matching"""
        mentioned_columns = []

        # Direct column name matching
        for col in self.columns:
            if col.lower() in query:
                mentioned_columns.append(col)

        # Alias matching
        for col, aliases in self.column_aliases.items():
            for alias in aliases:
                if alias in query and col not in mentioned_columns:
                    mentioned_columns.append(col)
                    break

        # Fuzzy matching for partial matches
        query_words = query.split()
        for word in query_words:
            if len(word) > 3:  # Only check words longer than 3 chars
                best_match = self._find_best_column_match(word)
                if best_match and best_match not in mentioned_columns:
                    mentioned_columns.append(best_match)

        return mentioned_columns

    def _find_best_column_match(self, word: str) -> Optional[str]:
        """Find best column match using fuzzy string matching"""
        best_ratio = 0
        best_match = None

        for col in self.columns:
            # Check against column name
            ratio = SequenceMatcher(None, word.lower(), col.lower()).ratio()
            if ratio > best_ratio and ratio > 0.6:  # 60% similarity threshold
                best_ratio = ratio
                best_match = col

            # Check against individual words in column name
            for col_word in col.lower().split():
                if len(col_word) > 2:
                    ratio = SequenceMatcher(None, word.lower(), col_word).ratio()
                    if ratio > best_ratio and ratio > 0.7:  # Higher threshold for word parts
                        best_ratio = ratio
                        best_match = col

        return best_match

    def _extract_filters(self, query: str) -> List[Dict[str, Any]]:
        """Extract filter conditions from query"""
        filters = []

        # Look for "in [location]" patterns
        location_pattern = r'in\s+([a-zA-Z\s]+?)(?:\s|$|,|\.|!|\?)'
        matches = re.findall(location_pattern, query, re.IGNORECASE)

        for match in matches:
            location = match.strip()
            # Find best matching location column
            location_cols = [col for col in self.columns
                           if any(word in col.lower() for word in ['borough', 'location', 'place', 'area'])]

            if location_cols:
                filters.append({
                    'column': location_cols[0],
                    'operator': 'contains',
                    'value': location
                })

        # Look for "with [condition]" patterns
        condition_pattern = r'with\s+([a-zA-Z\s]+?)(?:\s|$|,|\.|!|\?)'
        matches = re.findall(condition_pattern, query, re.IGNORECASE)

        for match in matches:
            condition = match.strip()
            # This could be expanded to handle more complex conditions
            filters.append({
                'column': 'condition',
                'operator': 'contains',
                'value': condition
            })

        return filters

    def _extract_aggregations(self, query: str) -> List[str]:
        """Extract aggregation operations from query"""
        aggregations = []

        agg_patterns = {
            'mean': ['average', 'mean', 'avg'],
            'sum': ['total', 'sum', 'add'],
            'count': ['count', 'number of', 'how many'],
            'max': ['maximum', 'max', 'highest', 'top'],
            'min': ['minimum', 'min', 'lowest', 'bottom']
        }

        for agg_type, keywords in agg_patterns.items():
            if any(keyword in query for keyword in keywords):
                aggregations.append(agg_type)

        return aggregations

    def _extract_grouping(self, query: str) -> List[str]:
        """Extract grouping columns from query"""
        group_by = []

        # Look for "by [column]" patterns
        by_pattern = r'by\s+([a-zA-Z\s]+?)(?:\s|$|,|\.|!|\?)'
        matches = re.findall(by_pattern, query, re.IGNORECASE)

        for match in matches:
            group_term = match.strip()
            matched_col = self._find_best_column_match(group_term)
            if matched_col:
                group_by.append(matched_col)

        return group_by

    def _extract_limit(self, query: str) -> Optional[int]:
        """Extract limit/top N from query"""
        # Look for "top N" or "first N" patterns
        number_patterns = [
            r'top\s+(\d+)',
            r'first\s+(\d+)',
            r'limit\s+(\d+)',
            r'only\s+(\d+)'
        ]

        for pattern in number_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return int(match.group(1))

        return None

    def _calculate_confidence(self, query: str, chart_type: str, columns: List[str]) -> float:
        """Calculate confidence score for the parsed intent"""
        score = 0.0

        # Base score for having any chart type match
        if chart_type != 'bar_chart':  # bar_chart is default
            score += 0.3

        # Score for column matches
        if columns:
            score += min(0.4, len(columns) * 0.1)

        # Score for query clarity (length and keywords)
        if len(query.split()) >= 4:
            score += 0.2

        # Score for specific keywords
        if any(word in query for word in ['show', 'create', 'generate', 'display']):
            score += 0.1

        return min(1.0, score)

    def build_viz_type(self, intent: QueryIntent) -> Dict[str, Any]:
        """Convert query intent to visualization type specification"""
        viz_type = {
            'type': intent.chart_type,
            'title': self._generate_title(intent),
            'columns': intent.target_columns,
            'filters': intent.filters,
            'aggregations': intent.aggregations,
            'group_by': intent.group_by,
            'limit': intent.limit,
            'confidence': intent.confidence
        }

        return viz_type

    def _generate_title(self, intent: QueryIntent) -> str:
        """Generate a descriptive, context-aware title for the visualization"""

        # Handle specific cases based on chart type and query content
        chart_type = intent.chart_type

        if chart_type == 'bar_chart':
            if intent.limit:
                return f"Top {intent.limit} {self._get_entity_name(intent)}"
            elif intent.group_by and intent.target_columns:
                main_metric = self._clean_column_name(intent.target_columns[0])
                group_by = self._clean_column_name(intent.group_by[0])
                return f"{main_metric} by {group_by}"
            elif intent.target_columns:
                main_col = self._clean_column_name(intent.target_columns[0])
                return f"Distribution of {main_col}"

        elif chart_type == 'pie_chart':
            if intent.target_columns:
                main_col = self._clean_column_name(intent.target_columns[0])
                return f"{main_col} Distribution"
            else:
                return "Data Distribution"

        elif chart_type == 'line_chart':
            if intent.target_columns:
                main_col = self._clean_column_name(intent.target_columns[0])
                return f"{main_col} Trends Over Time"
            else:
                return "Trend Analysis"

        elif chart_type == 'map':
            return "Geographic Distribution"

        elif chart_type == 'table':
            if intent.limit:
                return f"Top {intent.limit} Records"
            else:
                return "Data Table"

        # Default fallback with better formatting
        if intent.target_columns:
            main_col = self._clean_column_name(intent.target_columns[0])
            chart_name = chart_type.replace('_', ' ').title()
            return f"{main_col} - {chart_name}"
        else:
            return chart_type.replace('_', ' ').title()

    def _get_entity_name(self, intent: QueryIntent) -> str:
        """Get the appropriate entity name for the visualization"""
        if intent.group_by:
            group_col = intent.group_by[0].lower()
            if 'school' in group_col:
                return "Schools"
            elif 'company' in group_col or 'business' in group_col:
                return "Companies"
            elif 'region' in group_col or 'area' in group_col or 'location' in group_col:
                return "Regions"
            elif 'category' in group_col or 'type' in group_col:
                return "Categories"
            else:
                return self._clean_column_name(intent.group_by[0]) + "s"

        return "Items"

    def _clean_column_name(self, column_name: str) -> str:
        """Clean and format column names for display"""
        # Handle common column name patterns
        cleaned = column_name.replace('_', ' ').replace('-', ' ')

        # Convert to title case
        cleaned = cleaned.title()

        # Handle specific abbreviations and terms
        replacements = {
            'Sat ': 'SAT ',
            'Gpa': 'GPA',
            'Id': 'ID',
            'Url': 'URL',
            'Api': 'API',
            'Num Of': 'Number of',
            'Avg': 'Average'
        }

        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)

        return cleaned