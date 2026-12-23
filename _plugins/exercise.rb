# Hairline exercise block matching hrithik.me/writings/quantum-algorithms/
# Usage:
#   {% exercise %}
#   Question text in Markdown/LaTeX.
#   {% solution %}
#   Optional worked derivation in Markdown/LaTeX.
#   {% endexercise %}

module Jekyll
  module Tags
    SOLUTION_SPLIT = '<!-- VLSR_EXERCISE_SOLUTION_SPLIT -->'

    class SolutionTag < Liquid::Tag
      def render(_context)
        "\n#{SOLUTION_SPLIT}\n"
      end
    end

    class ExerciseTag < Liquid::Block
      def render(context)
        site = context.registers[:site]
        converter = site.find_converter_instance(::Jekyll::Converters::Markdown)
        raw = super(context)

        if raw.include?(SOLUTION_SPLIT)
          q_raw, s_raw = raw.split(SOLUTION_SPLIT, 2)
        else
          q_raw = raw
          s_raw = nil
        end

        q_html = converter.convert(q_raw.strip)
        sol_html = ''
        if s_raw && !s_raw.strip.empty?
          s_converted = converter.convert(s_raw.strip)
          sol_html = <<~HTML
            <details class="exercise-solution">
              <summary>Solution</summary>
              <div class="exercise-solution-body">#{s_converted}</div>
            </details>
          HTML
        end

        <<~HTML
          <aside class="exercise-box" role="note" aria-label="Exercise">
            <div class="exercise-rule-top"><span class="exercise-label">Exercise</span></div>
            <div class="exercise-body">#{q_html}</div>
            #{sol_html}
          </aside>
        HTML
      end
    end
  end
end

Liquid::Template.register_tag('solution', Jekyll::Tags::SolutionTag)
Liquid::Template.register_tag('exercise', Jekyll::Tags::ExerciseTag)
