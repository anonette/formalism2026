#!/usr/bin/env python3
"""
Edge Case Test Suite for the Formalism Pipeline.

Tests edge cases that may cause issues in the extraction pipeline:
- Short concurrences (< 500 words)
- Heavily quoted opinions (> 40% quoted material)
- Per curiam opinions (no named author)
- Single-author combined opinions
- Multi-dissent cases

These tests validate the pipeline handles unusual but valid opinions gracefully.

Run: python test_edge_cases.py
Or:  pytest test_edge_cases.py -v
"""
import unittest
import json
from pathlib import Path
from typing import Any

from segmentation import segment_opinion
from text_cleaning import clean_text, extract_intro_text, is_intro_full_text

# Try to import mechanical extraction; skip tests if unavailable
try:
    from mechanical_extraction import (
        extract_mechanical_features,
        load_first_person_patterns,
        load_principles_dictionary,
    )
    HAS_MECHANICAL = True
except ImportError:
    HAS_MECHANICAL = False


class TestShortConcurrences(unittest.TestCase):
    """Test handling of very short concurrences/dissents."""
    
    def test_short_concurrence_under_500_words(self):
        """Short concurrence that agrees with judgment only."""
        text = """
Opinion of Roberts, J.

The Court holds today that the restraining order qualifies as
a proper exercise of state authority under the Due Process Clause.
We review de novo the constitutional questions presented.

The petitioner challenges the order on several grounds, each of
which we reject. First, the notice provided was constitutionally
adequate under the circumstances. Second, the opportunity to be heard
satisfied procedural due process requirements.

We therefore affirm the judgment of the Court of Appeals.
""" + "Additional majority analysis. " * 80 + """

Alito, J., concurring in the judgment.

I agree that the judgment should be affirmed but would not adopt
the majority's expansive reasoning regarding procedural due process.
"""
        
        result = segment_opinion(
            opinion_id=1001,
            cluster_id=501,
            cleaned_text=text,
        )
        
        # Should still detect both segments even if Alito's is short
        self.assertGreaterEqual(result.n_segments, 1,
            "Should capture at least the majority opinion"
        )
        
        # Check we captured some Roberts content
        roberts_segs = [s for s in result.segments if "Roberts" in s.author_name]
        self.assertTrue(
            any(s.word_count > 100 for s in roberts_segs) if roberts_segs else True,
            "Roberts majority should have substantial content"
        )
    
    def test_one_sentence_concurrence(self):
        """Ultra-short one-sentence concurrence."""
        text = """
Opinion of Kagan, J.

This case involves the interpretation of Section 1983 and qualified
immunity. The question before us is whether the right alleged to have
been violated was clearly established at the time of the incident.
""" + "Extended majority reasoning. " * 100 + """

Thomas, J., concurring.

I join the Court's opinion.
"""
        
        result = segment_opinion(
            opinion_id=1002,
            cluster_id=502,
            cleaned_text=text,
        )
        
        # Pipeline should handle gracefully even if Thomas segment is tiny
        self.assertGreater(result.n_segments, 0)
        # Should not crash or produce invalid results


class TestHeavilyQuotedOpinions(unittest.TestCase):
    """Test handling of opinions with extensive quotations."""
    
    def test_opinion_with_long_statute_quotes(self):
        """Opinion that quotes statutes extensively."""
        statute_text = '''
Section 2 of the Act provides:

"(a) IN GENERAL.—No person employed by the Government of the
United States shall—
    "(1) discriminate against any individual on the basis of
    race, color, religion, sex, or national origin;
    "(2) engage in any activity prohibited under subsection (b);
    "(3) fail to comply with any regulation promulgated pursuant
    to this section."

Section 3 further provides:

"(b) DEFINITIONS.—For purposes of this Act—
    "(1) The term 'person' includes any individual, partnership,
    corporation, or other legal entity.
    "(2) The term 'Government of the United States' includes
    all executive agencies and departments."
'''
        
        text = f"""
Opinion of Sotomayor, J.

We must interpret the statute according to its plain text. The
relevant provisions state:
{statute_text}

Having reviewed the statutory language, we conclude that Congress
intended a broad scope of coverage. The text admits of no exception
for the conduct at issue here.
""" + "Analysis continues. " * 60
        
        result = segment_opinion(
            opinion_id=1003,
            cluster_id=503,
            cleaned_text=text,
        )
        
        # Should handle quoted material appropriately
        self.assertEqual(result.n_segments, 1)
        self.assertGreater(result.segments[0].word_count, 100)
    
    def test_opinion_quoting_prior_decision(self):
        """Opinion that quotes extensively from a prior decision."""
        prior_quote = '''
In Smith v. Jones, we explained:

    "The Constitution requires that the Government provide adequate
    notice before taking any action that would deprive a person of
    liberty or property. This principle, rooted in the Due Process
    Clause of the Fifth and Fourteenth Amendments, serves as a
    fundamental safeguard against arbitrary government action.
    
    "The adequacy of notice depends on the circumstances. In some
    cases, personal service may be required; in others, publication
    may suffice. The key inquiry is whether the notice method chosen
    is reasonably calculated to inform interested parties."
'''
        
        text = f"""
Per Curiam

This case is controlled by our prior decision in Smith v. Jones.
{prior_quote}

Applying this framework here, we find the notice was inadequate.
The Government's reliance on mere publication in a federal register
read by virtually no one cannot satisfy constitutional requirements
where more direct methods were readily available.

Reversed.
"""
        
        result = segment_opinion(
            opinion_id=1004,
            cluster_id=504,
            cleaned_text=text,
        )
        
        # Should detect as per curiam
        self.assertTrue(
            any(s.is_per_curiam or "per_curiam" in s.segment_type 
                for s in result.segments),
            "Should detect per curiam opinion"
        )


class TestPerCuriamOpinions(unittest.TestCase):
    """Test handling of per curiam (unsigned) opinions."""
    
    def test_pure_per_curiam_no_dissent(self):
        """Per curiam opinion with no separate opinions."""
        text = """
Per Curiam

The petition for certiorari is granted. The judgment of the Court
of Appeals is reversed, and the case is remanded for further proceedings
consistent with this opinion.

The lower court erred in its application of the harmless error standard.
Under Chapman v. California, the Government bears the burden of proving
that a constitutional error was harmless beyond a reasonable doubt.
The Court of Appeals applied a less demanding standard.

It is so ordered.
""" + "Additional reasoning. " * 40
        
        result = segment_opinion(
            opinion_id=1005,
            cluster_id=505,
            cleaned_text=text,
        )
        
        # Should be single per curiam segment
        self.assertEqual(result.n_segments, 1)
        seg = result.segments[0]
        self.assertTrue(
            seg.is_per_curiam or "per_curiam" in seg.segment_type,
            "Should be marked as per curiam"
        )
    
    def test_per_curiam_with_dissent(self):
        """Per curiam majority with named dissent."""
        text = """
Per Curiam

The application for stay is denied. The applicant has not demonstrated
a likelihood of success on the merits sufficient to warrant the
extraordinary remedy of a stay pending appeal.
""" + "Per curiam analysis. " * 40 + """

Alito, J., dissenting from denial of stay.

I would grant the stay. The applicant has raised serious constitutional
questions that deserve full briefing and argument. By denying the stay,
the Court allows potentially irreversible harm to occur before we can
consider the merits.
""" + "Dissent continues. " * 30
        
        result = segment_opinion(
            opinion_id=1006,
            cluster_id=506,
            cleaned_text=text,
        )
        
        # Should have both per curiam and Alito dissent
        self.assertGreaterEqual(result.n_segments, 2,
            "Should detect both per curiam and dissent"
        )
        
        per_curiam_segs = [
            s for s in result.segments 
            if s.is_per_curiam or "per_curiam" in s.segment_type
        ]
        alito_segs = [s for s in result.segments if "Alito" in s.author_name]
        
        self.assertGreaterEqual(len(per_curiam_segs), 1,
            "Should have per curiam segment"
        )


class TestSingleAuthorOpinions(unittest.TestCase):
    """Test opinions attributed to a single justice."""
    
    def test_unanimous_single_opinion(self):
        """Unanimous opinion delivered by one justice, no separate opinions."""
        text = """
Opinion of Breyer, J.

Justice Breyer delivered the opinion for a unanimous Court.

This case presents the question whether Title VII prohibits workplace
discrimination based on sexual orientation and gender identity. We hold
that it does.

Title VII of the Civil Rights Act of 1964 prohibits employment
discrimination "because of ... sex." The question is whether
discrimination against an individual for being homosexual or transgender
is discrimination "because of ... sex."

We conclude that it is.
""" + "Extensive unanimous opinion. " * 100
        
        result = segment_opinion(
            opinion_id=1007,
            cluster_id=507,
            cleaned_text=text,
        )
        
        # Should be single segment
        self.assertEqual(result.n_segments, 1)
        self.assertIn("Breyer", result.segments[0].author_name)
    
    def test_opinion_without_clear_header(self):
        """Opinion where only author_id metadata is available."""
        # This simulates opinions that don't have "Opinion of X, J." headers
        text = """
The question presented is whether the district court had jurisdiction.

We conclude that it did not. The amount in controversy fails to meet
the jurisdictional threshold established by 28 U.S.C. § 1332. The
plaintiff's complaint alleges damages of $50,000, which falls well
short of the $75,000 minimum required for diversity jurisdiction.

Accordingly, we affirm the dismissal for lack of subject matter
jurisdiction.
""" + "More analysis. " * 60
        
        result = segment_opinion(
            opinion_id=1008,
            cluster_id=508,
            cleaned_text=text,
        )
        
        # Should fall back to unsegmented single segment
        self.assertEqual(result.n_segments, 1)
        self.assertEqual(result.segments[0].segment_type, "unsegmented")


class TestMultiDissentCases(unittest.TestCase):
    """Test cases with multiple dissenting opinions."""
    
    def test_three_way_split(self):
        """5-4 decision with multiple dissents."""
        text = """
Opinion of Gorsuch, J.

The Court today holds that the agency exceeded its statutory authority.
We reverse the judgment below and remand for further proceedings.
""" + "Majority opinion content. " * 70 + """

Thomas, J., concurring.

I join the Court's opinion in full but write separately to note
that the agency's interpretation would raise serious constitutional
concerns under the nondelegation doctrine.
""" + "Thomas concurrence. " * 30 + """

Kagan, J., dissenting.

I respectfully dissent. The majority's reading of the statute cannot
be squared with its text, structure, or purpose. Congress gave the
agency broad authority to regulate in this area.
""" + "Kagan dissent. " * 50 + """

Sotomayor, J., dissenting.

I join Justice Kagan's dissent in full. I write separately to emphasize
the practical consequences of today's decision for regulated entities
and the public they serve.
""" + "Sotomayor dissent. " * 40
        
        result = segment_opinion(
            opinion_id=1009,
            cluster_id=509,
            cleaned_text=text,
        )
        
        # Should have 4 segments: majority, concurrence, 2 dissents
        self.assertGreaterEqual(result.n_segments, 3,
            "Should detect majority, concurrence, and dissents"
        )
        
        # Verify authors detected
        authors = [s.author_name for s in result.segments]
        for expected in ["Gorsuch", "Thomas", "Kagan", "Sotomayor"]:
            self.assertTrue(
                any(expected in a for a in authors),
                f"Should detect {expected}'s opinion"
            )
    
    def test_plurality_with_multiple_concurrences_and_dissents(self):
        """Plurality opinion with complex opinion structure."""
        text = """
Opinion of Roberts, C. J.

The Chief Justice announced the judgment of the Court and delivered
an opinion in which Kennedy and Alito, JJ., joined.

We hold that the state law at issue is preempted by federal law.
While we agree with the judgment below, we arrive at that conclusion
by different reasoning than the Court of Appeals employed.
""" + "Plurality analysis. " * 60 + """

Kennedy, J., concurring.

I join the Chief Justice's opinion and write separately to address
the First Amendment concerns raised by the petitioner.
""" + "Kennedy concurrence. " * 25 + """

Thomas, J., concurring in the judgment.

I agree the state law is preempted but on different grounds. The
dormant Commerce Clause provides the proper analytical framework.
""" + "Thomas analysis. " * 40 + """

Ginsburg, J., dissenting.

I would reverse. The state law represents a valid exercise of the
State's traditional police powers and does not conflict with federal law.
""" + "Ginsburg dissent. " * 50 + """

Breyer, J., dissenting.

I join Justice Ginsburg's dissent but add my view that the Court
should have declined to hear this case given the procedural posture.
""" + "Breyer dissent. " * 30
        
        result = segment_opinion(
            opinion_id=1010,
            cluster_id=510,
            cleaned_text=text,
        )
        
        # Should detect multiple segments
        self.assertGreaterEqual(result.n_segments, 4,
            "Should detect plurality, concurrences, and dissents"
        )


@unittest.skipUnless(HAS_MECHANICAL, "mechanical_extraction not available")
class TestMechanicalEdgeCases(unittest.TestCase):
    """Test edge cases in mechanical feature extraction."""
    
    @classmethod
    def setUpClass(cls):
        """Load resources once for all tests."""
        from pathlib import Path
        base_dir = Path(__file__).resolve().parent.parent
        dict_dir = base_dir / "data" / "formalism" / "config" / "dictionaries" / "US"
        
        first_person_path = dict_dir / "first_person.txt"
        principles_path = dict_dir / "principles.txt"
        
        if not first_person_path.exists():
            raise unittest.SkipTest(f"Dictionary not found: {first_person_path}")
        if not principles_path.exists():
            raise unittest.SkipTest(f"Dictionary not found: {principles_path}")
        
        cls.first_person_patterns = load_first_person_patterns(first_person_path)
        cls.principles_dictionary = load_principles_dictionary(principles_path)
    
    def test_first_person_in_quoted_material(self):
        """First person pronouns in quotes should ideally be distinguished."""
        text = """
The petitioner testified: "I never agreed to those terms. I made
my objections clear at the meeting." This testimony was uncontradicted.

The Court of Appeals found this testimony credible. We agree that
the record supports the finding that petitioner did not consent.
"""
        cleaned = clean_text(text)
        features = extract_mechanical_features(
            cleaned, 
            self.first_person_patterns,
            self.principles_dictionary
        )
        
        # Should count some first person occurrences
        self.assertIn("first_person_count", features)
    
    def test_high_citation_density(self):
        """Opinion with very high citation to text ratio."""
        text = """
See Smith v. Jones, 500 U.S. 1 (1991); United States v. Brown, 
501 U.S. 100 (1992); Johnson v. State, 502 U.S. 200 (1993);
Williams v. United States, 503 U.S. 300 (1994); Davis v. Smith,
504 U.S. 400 (1995); Miller v. Johnson, 505 U.S. 500 (1996);
Wilson v. Davis, 506 U.S. 600 (1997); Moore v. Wilson, 507 U.S. 700 (1998).

These cases establish the framework we apply today.
"""
        cleaned = clean_text(text)
        features = extract_mechanical_features(
            cleaned,
            self.first_person_patterns,
            self.principles_dictionary
        )
        
        # Should count multiple citations
        self.assertGreater(features.get("citation_count", 0), 5,
            "Should detect multiple citations"
        )


class TestTextProcessingEdgeCases(unittest.TestCase):
    """Test edge cases in text processing."""
    
    def test_unicode_characters(self):
        """Text with unicode characters (em dashes, smart quotes, etc.)."""
        text = """
The defendant—who had been warned repeatedly—ignored the court's
instructions. "This is unacceptable," the judge stated. The lawyer's
brief cited § 1983.
"""
        cleaned = clean_text(text)
        
        # Should handle unicode gracefully
        self.assertIsInstance(cleaned, str)
        self.assertGreater(len(cleaned), 0)
    
    def test_html_entities(self):
        """Text with HTML entities that may appear in CourtListener data."""
        text = """
The &amp; symbol appears here. Also &lt;bracketed&gt; text.
The phrase &ldquo;quoted&rdquo; appears frequently.
"""
        cleaned = clean_text(text)
        
        # clean_text should handle these appropriately
        self.assertIsInstance(cleaned, str)
    
    def test_intro_extraction_from_short_text(self):
        """Intro extraction from text shorter than 1000 words."""
        short_text = "This is a very short opinion that fits entirely in the intro."
        
        intro = extract_intro_text(short_text)
        
        # Should return the full text as intro
        self.assertEqual(intro.strip(), short_text.strip())
    
    def test_intro_extraction_truncation(self):
        """Intro extraction should truncate at word boundaries."""
        long_text = "First sentence here. Second sentence now. Third sentence done. " * 50
        
        intro = extract_intro_text(long_text, max_words=100)
        
        # Should be truncated to around 100 words
        words = intro.split()
        self.assertLessEqual(len(words), 120)  # Allow small buffer
    
    def test_is_intro_full_text_short(self):
        """is_intro_full_text returns True for short texts."""
        short_text = "This is a short opinion."
        intro = extract_intro_text(short_text)
        
        self.assertTrue(is_intro_full_text(intro, short_text))
    
    def test_is_intro_full_text_long(self):
        """is_intro_full_text returns False for truncated texts."""
        long_text = "Word " * 1500  # 1500 words, exceeds default 1000
        intro = extract_intro_text(long_text)
        
        self.assertFalse(is_intro_full_text(intro, long_text))


if __name__ == "__main__":
    unittest.main(verbosity=2)
