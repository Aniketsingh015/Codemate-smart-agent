"""
Export module for generating Markdown and PDF reports.
Handles formatting and exporting research results to various formats.
"""

import os
import logging
from typing import Dict, List, Optional
from pathlib import Path
from datetime import datetime
import markdown
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
import textwrap

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MarkdownExporter:
    """Exports research results to Markdown format."""
    
    def __init__(self):
        pass
    
    def export_research_report(self, report: Dict, output_path: str) -> str:
        """Export a research report to Markdown."""
        logger.info(f"Exporting research report to Markdown: {output_path}")
        
        markdown_content = self._generate_markdown_content(report)
        
        # Ensure output directory exists
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Write to file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        logger.info(f"Markdown report saved to: {output_path}")
        return str(output_file)
    
    def _generate_markdown_content(self, report: Dict) -> str:
        """Generate Markdown content from report data."""
        lines = []
        
        # Title
        title = report.get('title', 'Research Report')
        lines.append(f"# {title}")
        lines.append("")
        
        # Metadata
        metadata = report.get('metadata', {})
        lines.append("## Report Information")
        lines.append("")
        lines.append(f"- **Generated:** {metadata.get('generated_at', 'Unknown')}")
        lines.append(f"- **Query:** {report.get('query', 'N/A')}")
        lines.append(f"- **Sources Analyzed:** {metadata.get('total_sources', 0)}")
        lines.append(f"- **Chunks Processed:** {metadata.get('total_chunks_analyzed', 0)}")
        lines.append(f"- **Confidence Score:** {metadata.get('overall_confidence', 0.0):.2f}")
        lines.append("")
        
        # Executive Summary
        lines.append("## Executive Summary")
        lines.append("")
        executive_summary = report.get('executive_summary', '')
        if executive_summary:
            lines.append(executive_summary)
        else:
            lines.append("No summary available.")
        lines.append("")
        
        # Methodology
        methodology = report.get('methodology', {})
        if methodology:
            lines.append("## Methodology")
            lines.append("")
            lines.append(f"**Approach:** {methodology.get('approach', 'Standard analysis')}")
            lines.append("")
            
            reasoning_steps = methodology.get('reasoning_steps', [])
            if reasoning_steps:
                lines.append("### Reasoning Steps")
                lines.append("")
                for i, step in enumerate(reasoning_steps, 1):
                    lines.append(f"{i}. **{step.get('step', 'Step')}** ({step.get('type', 'unknown')})")
                    lines.append(f"   - {step.get('description', 'No description')}")
                    lines.append(f"   - Confidence: {step.get('confidence', 0.0):.2f}")
                    lines.append("")
        
        # Key Findings
        findings = report.get('findings', {})
        if findings:
            lines.append("## Key Findings")
            lines.append("")
            
            key_findings = findings.get('key_findings', [])
            if key_findings:
                for finding in key_findings:
                    lines.append(f"- {finding}")
                lines.append("")
        
        # Detailed Analysis
        detailed_analysis = report.get('detailed_analysis', {})
        if detailed_analysis:
            lines.append("## Detailed Analysis")
            lines.append("")
            
            sections = detailed_analysis.get('sections', [])
            for section in sections:
                section_title = section.get('title', 'Section')
                lines.append(f"### {section_title}")
                lines.append("")
                
                content = section.get('content', '')
                if content:
                    lines.append(content)
                    lines.append("")
                
                key_points = section.get('key_points', [])
                if key_points:
                    lines.append("**Key Points:**")
                    for point in key_points:
                        lines.append(f"- {point}")
                    lines.append("")
                
                confidence = section.get('confidence', 0.0)
                source_count = section.get('source_count', 0)
                lines.append(f"*Confidence: {confidence:.2f} | Sources: {source_count}*")
                lines.append("")
        
        # Sources
        sources = report.get('sources', {})
        if sources:
            lines.append("## Sources")
            lines.append("")
            
            source_details = sources.get('source_details', [])
            if source_details:
                lines.append("| Source | Relevance | Chunks | Key Topics |")
                lines.append("|--------|-----------|---------|------------|")
                
                for source in source_details:
                    name = source.get('name', 'Unknown')
                    relevance = source.get('relevance_score', 0.0)
                    chunks = source.get('chunk_count', 0)
                    topics = ', '.join(source.get('key_topics', [])[:3])
                    lines.append(f"| {name} | {relevance:.2f} | {chunks} | {topics} |")
                lines.append("")
            
            most_relevant = sources.get('most_relevant_source')
            if most_relevant:
                lines.append(f"**Most Relevant Source:** {most_relevant}")
                lines.append("")
        
        # Confidence Assessment
        confidence_assessment = report.get('confidence_assessment', {})
        if confidence_assessment:
            lines.append("## Confidence Assessment")
            lines.append("")
            
            assessment = confidence_assessment.get('assessment', 'Unknown')
            explanation = confidence_assessment.get('explanation', '')
            lines.append(f"**Overall Assessment:** {assessment}")
            lines.append("")
            if explanation:
                lines.append(explanation)
                lines.append("")
            
            factors = confidence_assessment.get('factors', [])
            if factors:
                lines.append("**Contributing Factors:**")
                for factor in factors:
                    lines.append(f"- {factor}")
                lines.append("")
        
        # Recommendations
        recommendations = report.get('recommendations', [])
        if recommendations:
            lines.append("## Recommendations")
            lines.append("")
            for rec in recommendations:
                lines.append(f"- {rec}")
            lines.append("")
        
        # Footer
        lines.append("---")
        lines.append("")
        lines.append("*This report was generated by the Research Agent system.*")
        
        return "\n".join(lines)
    
    def export_synthesis_results(self, synthesis: Dict, output_path: str) -> str:
        """Export synthesis results to Markdown."""
        logger.info(f"Exporting synthesis results to Markdown: {output_path}")
        
        lines = []
        
        # Title
        query = synthesis.get('query', 'Research Query')
        lines.append(f"# Research Results: {query}")
        lines.append("")
        
        # Summary
        lines.append("## Summary")
        lines.append("")
        overall_summary = synthesis.get('overall_summary', '')
        if overall_summary:
            lines.append(overall_summary)
        lines.append("")
        
        # Sections
        sections = synthesis.get('sections', [])
        if sections:
            lines.append("## Detailed Information")
            lines.append("")
            
            for section in sections:
                title = section.get('title', 'Section')
                lines.append(f"### {title}")
                lines.append("")
                
                content = section.get('content', '')
                if content:
                    lines.append(content)
                    lines.append("")
                
                sources = section.get('sources', [])
                if sources:
                    lines.append(f"**Sources:** {', '.join(sources)}")
                    lines.append("")
        
        # Key Findings
        key_findings = synthesis.get('key_findings', [])
        if key_findings:
            lines.append("## Key Findings")
            lines.append("")
            for finding in key_findings:
                lines.append(f"- {finding}")
            lines.append("")
        
        # Metadata
        lines.append("## Analysis Details")
        lines.append("")
        lines.append(f"- **Total Sources:** {synthesis.get('total_sources', 0)}")
        lines.append(f"- **Chunks Analyzed:** {synthesis.get('total_chunks', 0)}")
        lines.append(f"- **Confidence:** {synthesis.get('confidence', 0.0):.2f}")
        lines.append(f"- **Generated:** {synthesis.get('generated_at', 'Unknown')}")
        
        # Write to file
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        
        logger.info(f"Synthesis results saved to: {output_path}")
        return str(output_file)


class PDFExporter:
    """Exports research results to PDF format."""
    
    def __init__(self):
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
    
    def _setup_custom_styles(self):
        """Setup custom paragraph styles."""
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Title'],
            fontSize=18,
            spaceAfter=30,
            alignment=TA_CENTER
        ))
        
        self.styles.add(ParagraphStyle(
            name='CustomHeading',
            parent=self.styles['Heading1'],
            fontSize=14,
            spaceAfter=12,
            spaceBefore=20
        ))
        
        self.styles.add(ParagraphStyle(
            name='CustomSubheading',
            parent=self.styles['Heading2'],
            fontSize=12,
            spaceAfter=8,
            spaceBefore=15
        ))
        
        self.styles.add(ParagraphStyle(
            name='CustomBody',
            parent=self.styles['Normal'],
            fontSize=10,
            spaceAfter=6,
            alignment=TA_JUSTIFY
        ))
        
        self.styles.add(ParagraphStyle(
            name='CustomBullet',
            parent=self.styles['Normal'],
            fontSize=10,
            spaceAfter=3,
            leftIndent=20
        ))
    
    def export_research_report(self, report: Dict, output_path: str) -> str:
        """Export a research report to PDF."""
        logger.info(f"Exporting research report to PDF: {output_path}")
        
        # Ensure output directory exists
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Create PDF document
        doc = SimpleDocTemplate(
            str(output_file),
            pagesize=A4,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=18
        )
        
        # Build content
        story = []
        self._add_title_page(story, report)
        self._add_executive_summary(story, report)
        self._add_methodology(story, report)
        self._add_findings(story, report)
        self._add_detailed_analysis(story, report)
        self._add_sources(story, report)
        self._add_confidence_assessment(story, report)
        self._add_recommendations(story, report)
        
        # Build PDF
        doc.build(story)
        
        logger.info(f"PDF report saved to: {output_path}")
        return str(output_file)
    
    def _add_title_page(self, story: List, report: Dict):
        """Add title page to PDF."""
        title = report.get('title', 'Research Report')
        story.append(Paragraph(title, self.styles['CustomTitle']))
        story.append(Spacer(1, 20))
        
        # Metadata
        metadata = report.get('metadata', {})
        query = report.get('query', 'N/A')
        
        info_data = [
            ['Query:', query],
            ['Generated:', metadata.get('generated_at', 'Unknown')],
            ['Sources:', str(metadata.get('total_sources', 0))],
            ['Confidence:', f"{metadata.get('overall_confidence', 0.0):.2f}"]
        ]
        
        info_table = Table(info_data, colWidths=[1.5*inch, 4*inch])
        info_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        
        story.append(info_table)
        story.append(Spacer(1, 30))
    
    def _add_executive_summary(self, story: List, report: Dict):
        """Add executive summary section."""
        story.append(Paragraph("Executive Summary", self.styles['CustomHeading']))
        
        summary = report.get('executive_summary', 'No summary available.')
        story.append(Paragraph(summary, self.styles['CustomBody']))
        story.append(Spacer(1, 20))
    
    def _add_methodology(self, story: List, report: Dict):
        """Add methodology section."""
        methodology = report.get('methodology', {})
        if not methodology:
            return
        
        story.append(Paragraph("Methodology", self.styles['CustomHeading']))
        
        approach = methodology.get('approach', 'Standard analysis')
        story.append(Paragraph(f"<b>Approach:</b> {approach}", self.styles['CustomBody']))
        
        reasoning_steps = methodology.get('reasoning_steps', [])
        if reasoning_steps:
            story.append(Paragraph("Reasoning Steps:", self.styles['CustomSubheading']))
            
            for i, step in enumerate(reasoning_steps, 1):
                step_text = f"{i}. <b>{step.get('step', 'Step')}</b> ({step.get('type', 'unknown')})"
                story.append(Paragraph(step_text, self.styles['CustomBullet']))
                
                desc = step.get('description', 'No description')
                story.append(Paragraph(f"   {desc}", self.styles['CustomBody']))
        
        story.append(Spacer(1, 20))
    
    def _add_findings(self, story: List, report: Dict):
        """Add key findings section."""
        findings = report.get('findings', {})
        if not findings:
            return
        
        story.append(Paragraph("Key Findings", self.styles['CustomHeading']))
        
        key_findings = findings.get('key_findings', [])
        for finding in key_findings:
            story.append(Paragraph(f"• {finding}", self.styles['CustomBullet']))
        
        story.append(Spacer(1, 20))
    
    def _add_detailed_analysis(self, story: List, report: Dict):
        """Add detailed analysis section."""
        detailed_analysis = report.get('detailed_analysis', {})
        if not detailed_analysis:
            return
        
        story.append(Paragraph("Detailed Analysis", self.styles['CustomHeading']))
        
        sections = detailed_analysis.get('sections', [])
        for section in sections:
            title = section.get('title', 'Section')
            story.append(Paragraph(title, self.styles['CustomSubheading']))
            
            content = section.get('content', '')
            if content:
                # Wrap long content
                wrapped_content = self._wrap_text(content, 80)
                story.append(Paragraph(wrapped_content, self.styles['CustomBody']))
            
            key_points = section.get('key_points', [])
            if key_points:
                story.append(Paragraph("<b>Key Points:</b>", self.styles['CustomBody']))
                for point in key_points:
                    wrapped_point = self._wrap_text(point, 75)
                    story.append(Paragraph(f"• {wrapped_point}", self.styles['CustomBullet']))
            
            confidence = section.get('confidence', 0.0)
            source_count = section.get('source_count', 0)
            story.append(Paragraph(
                f"<i>Confidence: {confidence:.2f} | Sources: {source_count}</i>",
                self.styles['CustomBody']
            ))
            story.append(Spacer(1, 10))
        
        story.append(Spacer(1, 20))
    
    def _add_sources(self, story: List, report: Dict):
        """Add sources section."""
        sources = report.get('sources', {})
        if not sources:
            return
        
        story.append(Paragraph("Sources", self.styles['CustomHeading']))
        
        source_details = sources.get('source_details', [])
        if source_details:
            # Create table data
            table_data = [['Source', 'Relevance', 'Chunks', 'Key Topics']]
            
            for source in source_details:
                name = source.get('name', 'Unknown')
                relevance = f"{source.get('relevance_score', 0.0):.2f}"
                chunks = str(source.get('chunk_count', 0))
                topics = ', '.join(source.get('key_topics', [])[:2])  # Limit for space
                
                table_data.append([name, relevance, chunks, topics])
            
            sources_table = Table(table_data, colWidths=[2*inch, 1*inch, 1*inch, 2*inch])
            sources_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            
            story.append(sources_table)
        
        most_relevant = sources.get('most_relevant_source')
        if most_relevant:
            story.append(Spacer(1, 10))
            story.append(Paragraph(
                f"<b>Most Relevant Source:</b> {most_relevant}",
                self.styles['CustomBody']
            ))
        
        story.append(Spacer(1, 20))
    
    def _add_confidence_assessment(self, story: List, report: Dict):
        """Add confidence assessment section."""
        confidence_assessment = report.get('confidence_assessment', {})
        if not confidence_assessment:
            return
        
        story.append(Paragraph("Confidence Assessment", self.styles['CustomHeading']))
        
        assessment = confidence_assessment.get('assessment', 'Unknown')
        explanation = confidence_assessment.get('explanation', '')
        
        story.append(Paragraph(f"<b>Overall Assessment:</b> {assessment}", self.styles['CustomBody']))
        if explanation:
            story.append(Paragraph(explanation, self.styles['CustomBody']))
        
        factors = confidence_assessment.get('factors', [])
        if factors:
            story.append(Paragraph("<b>Contributing Factors:</b>", self.styles['CustomBody']))
            for factor in factors:
                story.append(Paragraph(f"• {factor}", self.styles['CustomBullet']))
        
        story.append(Spacer(1, 20))
    
    def _add_recommendations(self, story: List, report: Dict):
        """Add recommendations section."""
        recommendations = report.get('recommendations', [])
        if not recommendations:
            return
        
        story.append(Paragraph("Recommendations", self.styles['CustomHeading']))
        
        for rec in recommendations:
            story.append(Paragraph(f"• {rec}", self.styles['CustomBullet']))
        
        story.append(Spacer(1, 20))
        
        # Footer
        story.append(Spacer(1, 30))
        story.append(Paragraph(
            "<i>This report was generated by the Research Agent system.</i>",
            self.styles['CustomBody']
        ))
    
    def _wrap_text(self, text: str, width: int) -> str:
        """Wrap text to specified width."""
        return ' '.join(textwrap.wrap(text, width=width))


class ExportManager:
    """Main export manager that coordinates different export formats."""
    
    def __init__(self, reports_dir: str):
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        self.markdown_exporter = MarkdownExporter()
        self.pdf_exporter = PDFExporter()
    
    def export_research_report(self, report: Dict, base_filename: str, 
                             formats: List[str] = None) -> Dict[str, str]:
        """Export research report in multiple formats."""
        if formats is None:
            formats = ['markdown', 'pdf']
        
        exported_files = {}
        
        # Generate timestamp for unique filenames
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        for format_type in formats:
            if format_type.lower() == 'markdown':
                filename = f"{base_filename}_{timestamp}.md"
                output_path = self.reports_dir / filename
                exported_files['markdown'] = self.markdown_exporter.export_research_report(
                    report, str(output_path)
                )
            
            elif format_type.lower() == 'pdf':
                filename = f"{base_filename}_{timestamp}.pdf"
                output_path = self.reports_dir / filename
                exported_files['pdf'] = self.pdf_exporter.export_research_report(
                    report, str(output_path)
                )
        
        return exported_files
    
    def export_synthesis_results(self, synthesis: Dict, base_filename: str) -> str:
        """Export synthesis results to Markdown."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{base_filename}_{timestamp}.md"
        output_path = self.reports_dir / filename
        
        return self.markdown_exporter.export_synthesis_results(
            synthesis, str(output_path)
        )
    
    def list_exported_reports(self) -> List[Dict]:
        """List all exported reports."""
        reports = []
        
        for file_path in self.reports_dir.glob("*"):
            if file_path.is_file():
                reports.append({
                    'filename': file_path.name,
                    'path': str(file_path),
                    'size': file_path.stat().st_size,
                    'modified': datetime.fromtimestamp(file_path.stat().st_mtime).isoformat(),
                    'format': file_path.suffix[1:] if file_path.suffix else 'unknown'
                })
        
        # Sort by modification time (newest first)
        reports.sort(key=lambda x: x['modified'], reverse=True)
        
        return reports
