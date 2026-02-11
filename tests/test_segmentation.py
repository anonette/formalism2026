#!/usr/bin/env python3
"""
Segmentation Unit Tests.

Tests segmentation logic with known patterns of combined Supreme Court opinions.
These tests serve as regression guards against segmentation drift.

Run: python test_segmentation.py
Or:  pytest test_segmentation.py -v
"""
import unittest
from segmentation import segment_opinion, OpinionSegment, SegmentationResult


class TestSegmentationBasic(unittest.TestCase):
    """Basic segmentation functionality tests."""
    
    def test_empty_text_returns_warning(self):
        """Empty text should return result with warning, no segments."""
        result = segment_opinion(
            opinion_id=1,
            cluster_id=1,
            cleaned_text="",
        )
        self.assertEqual(result.n_segments, 0)
        self.assertIn("Empty text", " ".join(result.warnings))
    
    def test_no_headers_single_segment_fallback(self):
        """Text without headers should be treated as single unsegmented segment."""
        text = "This is a long opinion with no clear authorship headers. " * 100
        result = segment_opinion(
            opinion_id=1,
            cluster_id=1,
            cleaned_text=text,
        )
        self.assertEqual(result.n_segments, 1)
        self.assertEqual(result.segments[0].segment_type, "unsegmented")
        self.assertIn("No authored headers", " ".join(result.warnings))


class TestSegmentationPatterns(unittest.TestCase):
    """Tests for specific opinion patterns found in SCOTUS cases."""
    
    def test_opinion_of_justice_header(self):
        """Standard 'Opinion of NAME, J.' header detection."""
        text = """
SYLLABUS

This is the syllabus section with case summary.

Opinion of Roberts, J.

The Chief Justice's opinion begins here. This is the majority opinion
discussing the facts of the case and the legal reasoning. We hold that
the lower court's decision should be affirmed. The petitioner's arguments
fail for the following reasons...

This continues for many paragraphs establishing the legal framework
and applying it to the facts at hand. The decision represents a careful
balance of competing interests under the applicable legal standards.
""" + "Additional content. " * 100
        
        result = segment_opinion(
            opinion_id=100,
            cluster_id=50,
            cleaned_text=text,
        )
        
        # Should have at least 1 segment attributed to Roberts
        roberts_segs = [s for s in result.segments if "Roberts" in s.author_name]
        self.assertGreaterEqual(len(roberts_segs), 1)
        self.assertEqual(roberts_segs[0].author_name, "Roberts")
    
    def test_justice_concurring_header(self):
        """'NAME, J., concurring' header detection."""
        text = """
Opinion of Kagan, J.

This is the majority opinion by Justice Kagan. The Court holds that
the statute in question must be interpreted according to its plain text.
We begin with the statutory language itself, which provides clear guidance
on the matter before us.

The legislative history confirms our reading of the text. Congress intended
to establish a framework that would balance competing interests while
maintaining clear boundaries. Our interpretation honors that balance.
""" + "More majority content. " * 50 + """

Thomas, J., concurring.

Although I agree with the Court's judgment, I write separately to 
emphasize the importance of originalist interpretation in these matters.
The historical record supports the majority's conclusion but for different
reasons than those articulated in the Court's opinion.

I would ground the analysis in the original public meaning of the
constitutional text at the time of ratification. This approach yields
the same result but provides a more stable foundation for future cases.
""" + "More concurrence content. " * 30
        
        result = segment_opinion(
            opinion_id=200,
            cluster_id=100,
            cleaned_text=text,
        )
        
        # Should detect Thomas concurrence
        thomas_segs = [s for s in result.segments if "Thomas" in s.author_name]
        self.assertGreaterEqual(len(thomas_segs), 1, "Should find Thomas segment")
        
        # Should be marked as concurring
        thomas_concurring = [
            s for s in result.segments 
            if "Thomas" in s.author_name and "concur" in s.segment_type
        ]
        self.assertGreaterEqual(len(thomas_concurring), 1, 
            "Thomas's opinion should be marked as concurrence"
        )
    
    def test_per_curiam_detection(self):
        """Per Curiam opinion header detection."""
        text = """
Per Curiam

This case comes before the Court on a motion for summary reversal.
The lower court's decision clearly conflicts with our precedent in
Smith v. Jones (2020). That case established that regulatory agencies
must provide adequate notice before implementing substantial policy changes.

Here, the agency failed to meet that standard. The regulation was
promulgated without the required procedural safeguards, rendering it
invalid under the Administrative Procedure Act. We therefore reverse.
""" + "Additional per curiam content. " * 50
        
        result = segment_opinion(
            opinion_id=300,
            cluster_id=150,
            cleaned_text=text,
        )
        
        per_curiam_segs = [
            s for s in result.segments 
            if s.is_per_curiam or "per_curiam" in s.segment_type
        ]
        self.assertGreaterEqual(len(per_curiam_segs), 1,
            "Should detect Per Curiam segment"
        )
    
    def test_multiple_opinions_combined(self):
        """Combined opinion with majority, concurrence, and dissent."""
        text = """
Opinion of Sotomayor, J.

This is the majority opinion of the Court. Justice Sotomayor delivers
the opinion for a majority of the justices. We consider today whether
the Fourth Amendment prohibits warrantless searches of digital devices
incident to arrest.

The Government argues that such searches fall within a recognized
exception to the warrant requirement. We disagree. The unique nature
of digital devices demands different treatment than the physical
containers addressed in our prior cases.

We hold that officers must generally secure a warrant before searching
the digital contents of a cell phone seized incident to arrest.
""" + "More majority opinion. " * 60 + """

Alito, J., concurring in part and dissenting in part.

I agree with the Court's ultimate conclusion but would adopt a different
analytical framework. The majority's approach, while reaching the correct
result, fails to adequately account for legitimate law enforcement needs.

In my view, exigent circumstances should more readily justify warrantless
searches of mobile devices when there is reason to believe evidence
may be remotely destroyed.
""" + "More Alito content. " * 40 + """

Gorsuch, J., dissenting.

I respectfully dissent. The Court's opinion fundamentally misconstrues
the historical understanding of the Fourth Amendment search incident
to arrest doctrine. At the founding, searches of items on an arrestee's
person were considered per se reasonable.

Nothing in the original meaning of the Constitution supports the
categorical rule announced today. I would affirm the judgment below.
""" + "More dissent content. " * 40
        
        result = segment_opinion(
            opinion_id=400,
            cluster_id=200,
            cleaned_text=text,
        )
        
        # Should have multiple segments
        self.assertGreaterEqual(result.n_segments, 3, 
            "Should detect at least 3 segments (majority, concurrence, dissent)"
        )
        
        # Check each author is found
        authors = [s.author_name for s in result.segments]
        self.assertTrue(
            any("Sotomayor" in a for a in authors),
            "Should find Sotomayor segment"
        )
        self.assertTrue(
            any("Alito" in a for a in authors),
            "Should find Alito segment"
        )
        self.assertTrue(
            any("Gorsuch" in a for a in authors),
            "Should find Gorsuch segment"
        )


class TestSegmentationEdgeCases(unittest.TestCase):
    """Edge cases in segmentation."""
    
    def test_repeated_header_deduplication(self):
        """Repeated page headers should be deduplicated."""
        # This simulates page headers that repeat the author name
        text = """
Opinion of Jackson, J.

This is the beginning of Justice Jackson's opinion with substantial
legal analysis and reasoning. The case presents important questions
about the scope of federal jurisdiction.

Opinion of Jackson, J.

The above repetition is a page header, not a new opinion. The same
opinion continues here with further analysis of the jurisdictional
questions raised by the parties.

We conclude that the district court had jurisdiction over this matter
and that its judgment should be affirmed.
""" + "More content. " * 80
        
        result = segment_opinion(
            opinion_id=500,
            cluster_id=250,
            cleaned_text=text,
        )
        
        # Should NOT create multiple Jackson segments for the same opinion
        jackson_segs = [s for s in result.segments if "Jackson" in s.author_name]
        
        # The algorithm should recognize repeated headers and not split unnecessarily
        # We expect either 1 segment (deduplicated) or 2 max if treated as separate
        self.assertLessEqual(len(jackson_segs), 2,
            "Should handle repeated page headers reasonably"
        )
    
    def test_short_segment_below_minimum(self):
        """Very short text sections may be filtered or merged."""
        text = """
Opinion of Barrett, J.

Yes. We agree with the judgment below.

Kavanaugh, J., dissenting.

No. The majority is wrong for the following extensive reasons that
I will now elaborate in great detail over many paragraphs.
""" + "Extensive dissent content continues. " * 100
        
        result = segment_opinion(
            opinion_id=600,
            cluster_id=300,
            cleaned_text=text,
            min_segment_words=300,  # Barrett's segment is too short
        )
        
        # Kavanaugh's longer dissent should be present
        kavanaugh_segs = [s for s in result.segments if "Kavanaugh" in s.author_name]
        self.assertGreaterEqual(len(kavanaugh_segs), 1,
            "Long dissent should be captured"
        )
    
    def test_coverage_ratio_calculation(self):
        """Coverage ratio should reflect segmented vs total text."""
        text = """
Opinion of Roberts, J.

This is a complete opinion that should be fully captured by segmentation.
The entire text is covered by the Roberts segment header.
""" + "Full opinion content. " * 100
        
        result = segment_opinion(
            opinion_id=700,
            cluster_id=350,
            cleaned_text=text,
        )
        
        # Coverage should be high (close to 1.0) for well-formed opinions
        self.assertGreater(result.coverage_ratio, 0.5,
            "Coverage ratio should indicate good segmentation"
        )


class TestSegmentMetadata(unittest.TestCase):
    """Tests for segment metadata population."""
    
    def test_segment_id_format(self):
        """Segment IDs should follow expected format."""
        text = """
Opinion of Breyer, J.

This is Justice Breyer's opinion.
""" + "Opinion content. " * 100
        
        result = segment_opinion(
            opinion_id=800,
            cluster_id=400,
            cleaned_text=text,
        )
        
        for seg in result.segments:
            self.assertTrue(
                seg.segment_id.startswith("800_seg"),
                f"Segment ID {seg.segment_id} should start with opinion_id"
            )
    
    def test_word_count_populated(self):
        """Word count should be calculated for each segment."""
        text = """
Opinion of Ginsburg, J.

This opinion has specific content that we can count.
""" + "Word " * 500  # ~500 additional words
        
        result = segment_opinion(
            opinion_id=900,
            cluster_id=450,
            cleaned_text=text,
        )
        
        for seg in result.segments:
            self.assertGreater(seg.word_count, 0,
                f"Segment {seg.segment_id} should have positive word count"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
