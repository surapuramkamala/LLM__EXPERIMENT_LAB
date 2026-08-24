Architecture

                    LLM Experiment Lab
                           |
                    Experiment Runner
                           |
          +----------------+----------------+
          |                                 |
     Provider A                       Provider B
     OpenAI                           Google
          |                                 |
       Model A                           Model B
          |                                 |
          +----------------+----------------+
                           |
                    Evaluation Layer
                           |
        +------------------+------------------+
        |                  |                  |
    Response Time      Token Usage       Cost
        |                  |                  |
        +------------------+------------------+
                           |
                    Quality Evaluation
                           |
                    Comparison Report